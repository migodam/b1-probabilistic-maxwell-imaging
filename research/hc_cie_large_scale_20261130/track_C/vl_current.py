"""Array-independent, current-domain learning with an original TM state equation."""
from __future__ import annotations

from collections import Counter
from math import prod

import torch
from torch import nn

ARMS = ("iclm_vl", "vl_som_net", "unrolled_physics")
DEPTHS = {"iclm_vl": 3, "vl_som_net": 8, "unrolled_physics": 8}
TINY = 1e-12


def square(x):
    return x.real.square() + x.imag.square() if x.is_complex() else x.square()


def root(x):
    # Smooth energy norm with value and finite derivative at exact zero.
    return x / ((x + TINY).sqrt() + TINY ** .5)


class Green:
    def __init__(self, kernel, shape, counts=None):
        self.shape = tuple(shape)
        self.pad = kernel.shape[-2:]
        self.kernel = kernel
        self.spectrum = torch.fft.fft2(kernel)
        self.counts = counts if counts is not None else Counter()
        self.counts["Green_kernel_FFT_2D_transforms"] += kernel.shape[0]

    def apply(self, field, adjoint=False):
        b, n, t = field.shape
        if n != prod(self.shape):
            raise ValueError("Field does not match Green grid")
        image = field.transpose(1, 2).reshape(b, t, *self.shape)
        freq = torch.fft.fft2(image, s=self.pad)
        kernel = self.spectrum.conj() if adjoint else self.spectrum
        result = torch.fft.ifft2(freq * kernel[:, None])
        self.counts["Green_FFT_2D_transforms"] += b * t
        self.counts["Green_IFFT_2D_transforms"] += b * t
        self.counts["Green_adjoint_calls" if adjoint else "Green_forward_calls"] += 1
        return result[..., :self.shape[0], :self.shape[1]].reshape(b, t, n).transpose(1, 2)

    def adjoint_pair(self, other, field):
        """Reuse the padded FFT when the two lags use the same embedding."""
        if self.pad != other.pad:
            return self.apply(field, adjoint=True), other.apply(field, adjoint=True)
        b, n, t = field.shape
        image = field.transpose(1, 2).reshape(b, t, *self.shape)
        frequency = torch.fft.fft2(image, s=self.pad)
        out = []
        for operator in (self, other):
            value = torch.fft.ifft2(frequency * operator.spectrum[:, None].conj())
            value = value[..., :self.shape[0], :self.shape[1]]
            out.append(value.reshape(b, t, n).transpose(1, 2))
        self.counts["Green_FFT_2D_transforms"] += b * t
        self.counts["Green_IFFT_2D_transforms"] += 2 * b * t
        self.counts["Green_adjoint_calls"] += 2
        return tuple(out)

    def dense(self, sample):
        ij = torch.arange(prod(self.shape), device=self.kernel.device)
        row, col = ij // self.shape[1], ij % self.shape[1]
        return self.kernel[sample][
            (row[:, None] - row[None, :]) % self.pad[0],
            (col[:, None] - col[None, :]) % self.pad[1],
        ]


class Problem:
    """Public physics only. No other illumination or receiver targets are present."""

    def __init__(self, B, S, Y, mask, kernel, lossy_kernel, shape, kh, kL, lower, upper, start,
                 alpha_L=.9, counts=None):
        self.B, self.S = B, S
        self.mask = mask.bool()
        self.Y = torch.where(self.mask, Y, 0)
        self.shape = tuple(shape)
        self.kh, self.kL = kh.reshape(-1, 1), kL.reshape(-1, 1)
        self.lower, self.upper = lower.reshape(-1, 1), upper.reshape(-1, 1)
        self.start = start
        self.alpha_L = alpha_L
        self.counts = counts if counts is not None else Counter()
        self.lossless = Green(kernel, shape, self.counts)
        self.lossy = Green(lossy_kernel, shape, self.counts)
        self.source = self.mask.any(dim=1)
        self.nsource = self.source.sum(dim=1, keepdim=True).clamp_min(1)
        self.ndata = self.mask.sum(dim=(1, 2)).clamp_min(1)
        self.y2 = square(self.Y).sum(dim=(1, 2)).clamp_min(TINY)
        self.b2 = square(self.B).sum(dim=(1, 2)).clamp_min(TINY)
        self.visibility = VisibleSpace(self)

    def receive(self, current):
        self.counts["Port_forward_RHS"] += current.shape[0] * current.shape[-1]
        return torch.where(self.mask, self.S @ current, 0)

    def backproject(self, ports):
        self.counts["Port_adjoint_RHS"] += ports.shape[0] * ports.shape[-1]
        return self.S.mH @ torch.where(self.mask, ports, 0)

    def box(self, material):
        return torch.maximum(self.lower, torch.minimum(self.upper, material))


class VisibleSpace:
    """Physical row-space projector from each actual masked receiver matrix.

    Receiver Gram eigendecomposition is independent of material, and its right
    vectors define a noise-truncated orthogonal signal space for each source.
    The complementary current remains free and the visible part can also move.
    """

    def __init__(self, p, cut=.12):
        b, r, n = p.S.shape
        t = p.B.shape[-1]
        # Group identical masks inside each acquisition. This avoids duplicating
        # the setup on real sources which share exactly the same channels.
        mask = p.mask.transpose(1, 2)
        augmented = torch.cat([mask.to(torch.int32),
                               torch.arange(b, device=p.B.device, dtype=torch.int32)[:, None, None]
                               .expand(b, t, 1)], dim=-1)
        patterns, inverse = torch.unique(augmented.reshape(b * t, r + 1), dim=0, return_inverse=True)
        sample = patterns[:, -1].long()
        keep_rows = patterns[:, :r].bool()
        # Subsample one receiver Gram to each source's observed rows.
        n_kept = max(1, int(keep_rows.sum(dim=1).max()))
        ordered = keep_rows.to(torch.int32).argsort(dim=1, descending=True, stable=True)
        row_ids = ordered[:, :n_kept].contiguous()
        valid = keep_rows.gather(1, row_ids)
        full_gram = p.S @ p.S.mH
        gram = full_gram[sample[:, None, None], row_ids[:, :, None], row_ids[:, None, :]]
        gram = torch.where(valid[:, :, None] & valid[:, None, :], gram, 0).contiguous()
        spectrum, left = torch.linalg.eigh(gram)
        largest = spectrum[:, -1:].clamp_min(TINY)
        good = spectrum >= cut ** 2 * largest
        # Cap the effective rank rather than assigning a pseudo-inverse to
        # near-zero or all-missing receiver modes.
        rank = good.sum(dim=1)
        width = max(1, int(rank.max()))
        good = good[:, -width:]
        spectrum = spectrum[:, -width:]
        left = left[:, :, -width:].contiguous()
        inv_sigma = torch.where(good, spectrum.clamp_min(TINY).rsqrt(), 0)
        S = torch.where(valid[:, :, None], p.S[sample[:, None], row_ids], 0)
        right = (S.mH @ left) * inv_sigma[:, None, :]
        self.right = right[inverse].reshape(b, t, n, width)
        self.squared_singular_values = torch.where(good, spectrum, 0)[inverse].reshape(b, t, width)
        y = p.Y.transpose(1, 2).reshape(b * t, r).gather(1, row_ids[inverse])
        coefficients = (left[inverse].mH @ y[:, :, None]) * inv_sigma[inverse, :, None]
        self.current = ((self.right.reshape(b * t, n, width) @ coefficients)
                        .reshape(b, t, n).transpose(1, 2))
        self.rank = rank[inverse].reshape(b, t)
        self.counts = p.counts
        self.counts["receiver_Gram_eigh"] += patterns.shape[0]

    def project(self, x):
        self.counts["visible_project_RHS"] += x.shape[0] * x.shape[-1]
        return (self.right @ (self.right.mH @ x.transpose(1, 2).unsqueeze(-1)))             .squeeze(-1).transpose(1, 2)


def physical_quantities(p, current, material):
    field = p.B + p.lossless.apply(current)
    data = p.receive(current) - p.Y
    state = current - material[:, :, None] * field
    return field, data, state


def material_readout(p, current, field, old, beta):
    """Box minimizer of the local CIE residual at fixed current and total field."""
    # q = chi / (1 + beta*chi) turns the weighted state defect
    # into J - q*(E + beta*J), an ordinary convex least square.
    direction = field + beta[:, :, None] * current
    power = square(direction).sum(dim=-1)
    rhs = (direction.conj() * current).real.sum(dim=-1)
    lo = p.lower / (1. + beta * p.lower)
    hi = p.upper / (1. + beta * p.upper)
    ratio = torch.maximum(lo, torch.minimum(hi, rhs / power.clamp_min(TINY)))
    m = p.box(ratio / (1. - beta * ratio))
    return torch.where(power > TINY, m, old)


def current_step(p, current, material, wave, beta, mix, *, reuse_prediction=False):
    """Original CIE line minimizer along a virtual-absorption trial direction."""
    field, data, state = wave
    x = material[:, :, None]
    factor = (1. + beta[:, :, None] * x).reciprocal()
    raw = p.backproject(data)
    weighted_defect = state * factor.square()
    true_adjoint, virtual_adjoint = p.lossless.adjoint_pair(p.lossy, x * weighted_defect)
    scale_y = p.y2[:, None, None]
    scale_b = p.b2[:, None, None]
    g = raw / scale_y + (weighted_defect - true_adjoint) / scale_b
    proposal = g + mix * (true_adjoint - virtual_adjoint) / scale_b
    exact_energy = square(g).sum(dim=(1, 2))
    alignment = (g.conj() * proposal).real.sum(dim=(1, 2))
    direction = torch.where((alignment > .2 * exact_energy)[:, None, None], proposal, g)
    data_direction = p.receive(direction)
    field_direction = p.lossless.apply(direction)
    state_direction = factor * (direction - x * field_direction)
    curvature = square(data_direction).sum(dim=(1, 2)) / p.y2
    curvature = curvature + square(state_direction).sum(dim=(1, 2)) / p.b2
    slope = (g.conj() * direction).real.sum(dim=(1, 2))
    step = slope.clamp_min(0.) / curvature.clamp_min(TINY)
    step = step[:, None, None]
    update = step * direction
    moved = current - update
    if not reuse_prediction:
        return moved, update, raw
    field = field - step * field_direction
    data = data - step * data_direction
    return moved, update, raw, (field, data, moved - x * field)


def rms_sources(value, p):
    return root(square(value).sum(dim=-1) / p.nsource)


def local_features(p, chi, current, field, rdata, state, update, raw, beta, progress):
    current_rms = rms_sources(current, p)
    field_rms = rms_sources(field, p)
    state_rms = rms_sources(state, p)
    work_rms = rms_sources(update, p)
    raw_rms = rms_sources(raw, p)
    data2 = square(rdata).sum(dim=(1, 2))
    data_rel = root(data2 / p.y2)
    data_abs = root(data2 / p.ndata)
    field2 = square(field).sum(dim=-1).clamp_min(TINY)
    moment = (field.conj() * current).sum(dim=-1) / field2
    defect = (field.conj() * state).sum(dim=-1) / field2
    work = (field.conj() * update).sum(dim=-1) / field2
    bp = (field.conj() * raw).sum(dim=-1) / p.nsource
    native = [
        chi, current_rms, field_rms, state_rms, work_rms, raw_rms,
        moment.real, moment.imag, defect.real, defect.imag,
        work.real, work.imag, bp.real, bp.imag,
    ]
    globals_ = [data_abs[:, None], data_rel[:, None], beta, p.kh, p.kL / (2. * torch.pi),
                torch.full_like(beta, progress), torch.full_like(beta, p.alpha_L)]
    features = torch.stack(native + [value.expand_as(chi) for value in globals_], dim=1)
    return features.reshape(chi.shape[0], -1, *p.shape), data_rel, data_abs


def learned_scale(p, chi, current, field, state, update, beta, data_rel, data_abs):
    # Step-scale stationarity as well as the genuine residual. Nonzero
    # measurement error at a noisy optimum alone cannot move the current.
    eps = 1e-4
    next_material = material_readout(p, current, field, chi, beta)
    field_scale = eps + rms_sources(field, p)
    stationarity = rms_sources(update, p) / field_scale + (next_material - chi).abs()
    defect = rms_sources(state, p) / field_scale
    scale = torch.minimum(stationarity, defect + data_rel[:, None] + data_abs[:, None])
    return 1.35 * scale / (1. + .18 * scale), defect


class LocalCurrent(nn.Module):
    """Fixed-size receptive field; share weights across layers and all geometries."""

    def __init__(self, width=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(21, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 5, 3, padding=1),
        )
        nn.init.normal_(self.conv[-1].weight, std=.006)
        nn.init.zeros_(self.conv[-1].bias)
        self.width = width

    def forward(self, features):
        # Compress dynamic range without removing or normalizing native scale.
        features = features.sign() * torch.log1p(features.abs())
        return torch.tanh(self.conv(features)).flatten(2)


class CurrentNet(nn.Module):
    def __init__(self, arm, width=32):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.depth = arm, DEPTHS[arm]
        self.local = LocalCurrent(width) if arm != "unrolled_physics" else None

    def forward(self, p, trace=False, step_operator=None, initializer=None):
        if initializer is None:
            chi = p.start
            current = p.visibility.current
            # The visible current and native material start are both retained.
            # Do a real Born readout with the unattenuated incident field.
            zero_beta = torch.zeros_like(p.kh)
            chi = material_readout(p, current, p.B, chi, zero_beta)
        else:
            chi, current = initializer(p)
        wave = physical_quantities(p, current, chi)
        history = [self._trace(p, wave, chi, current, None, None)] if trace else None
        materials = [chi] if trace else None
        fixed_chi = chi
        for index in range(self.depth):
            s = index / max(self.depth - 1, 1)
            beta = (.42 - .32 * s) / (1. + (p.kh / .65).square())
            mix = .60 - .47 * s
            if step_operator is None:
                current, update, raw, (field, data, state) = current_step(
                    p, current, chi, wave, beta, mix, reuse_prediction=True)
            else:
                current, update, raw, (field, data, state) = step_operator(
                    p, current, chi, wave, beta, mix)
            scale = None
            if self.local is not None:
                features, data_rel, data_abs = local_features(
                    p, chi, current, field, data, state, update, raw, beta, s)
                coeff = self.local(features)
                scale, defect = learned_scale(
                    p, chi, current, field, state, update, beta, data_rel, data_abs)
                in_phase = torch.complex(coeff[:, 0], coeff[:, 1])[:, :, None]
                # A coherent and a state-defect direction; neither inserts an
                # additive image. A second pair releases visible/ambiguous parts.
                directional = (in_phase * field + coeff[:, 2, :, None] * state
                               / (1.0001 + defect[:, :, None])) * scale[:, :, None]
                vis_proposal = (1. + .45 * coeff[:, 3, :, None]) * directional
                dark_proposal = (1. + .45 * coeff[:, 4, :, None]) * directional
                # Apply the local gains before taking their orthogonal subspaces.
                learned = dark_proposal + p.visibility.project(vis_proposal - dark_proposal)
                current = current + torch.where(p.source[:, None, :], learned, 0)
                field = p.B + p.lossless.apply(current)
                data = p.receive(current) - p.Y
            if self.arm == "iclm_vl" and index + 1 < self.depth:
                chi = fixed_chi
            else:
                chi = material_readout(p, current, field, chi, beta)
            wave = (field, data, current - chi[:, :, None] * field)
            if trace:
                history.append(self._trace(p, wave, chi, current, beta, scale))
                materials.append(chi)
        return {"material": chi, "current": current, "field": wave[0], "data": wave[1],
                "state": wave[2], "history": history, "material_history": materials}

    @staticmethod
    def _trace(p, wave, material, current, beta, scale):
        _, data, state = wave
        axes = (1, 2)
        delta = p.visibility.project(current - p.visibility.current)
        absolute = square(data).sum(dim=axes).sqrt()
        return torch.stack([
            absolute, absolute / p.y2.sqrt(),
            square(state).sum(dim=axes).sqrt() / p.b2.sqrt(),
            square(delta).sum(dim=axes).sqrt(), material.amax(dim=1),
            (beta[:, 0] if beta is not None else torch.zeros_like(absolute)),
            (scale.mean(dim=1) if scale is not None else torch.zeros_like(absolute)),
        ], dim=-1)


TRACE_FIELDS = ("native_data_norm", "aux_relative_data", "original_state_over_incident",
                "visible_correction", "max_chi", "beta", "mean_learned_gate")
