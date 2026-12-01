"""Exact-support disk-cell VIE with the inherited nine-point cuDSS factor."""
from math import pi
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len
from scipy.special import jv
import torch

import assets  # Locate the inherited modules.
from cudss_factor import _SOLVE
from large_helmholtz import FullWaveSolver, TorchGreen, _gmres


class VolumeEngine(FullWaveSolver):
    """Retain the whole-grid factor and residual; compress exact Krylov coordinates."""

    def __init__(self, kernel, shape, material, *, k, side_length, radius,
                 method="helmholtz9", diagonal_shift=True, crop_support=True, **options):
        self.diagonal_shift = diagonal_shift
        self.crop_support = crop_support
        self.shift = (pi * radius**2 * shape[0] * shape[1] / side_length**2
                      * (2 * jv(1, k * radius) / (k * radius)) * k**2)
        self.support_green = None
        self.local_support = None
        super().__init__(kernel, shape, material, k=k, side_length=side_length, radius=radius,
                         method=method, **options)

    def _setup_sparse(self, k, side_length, radius, backend, setup):
        super()._setup_sparse(k, side_length, radius, backend, setup)
        start = perf_counter()
        if self.diagonal_shift and hasattr(self.factor, "stream"):
            # The identity L_0 L_m^-1 = I - q X L_m^-1 uses the same numeric factor.
            del self.factor.background
        setup["auxiliary_product"] = "diagonal_shift" if self.diagonal_shift else "sparse_background"
        setup["support_fft_shape"] = list(self.green.shape)
        setup["support_fft_pad"] = list(self.green.pad)
        if self._support is not None:
            self.support_material = self.material.index_select(0, self._support)[:, None]
            self._prepare_support_fft(setup)
        setup["support_setup_wall_seconds_before_sync"] = perf_counter() - start

    def _prepare_support_fft(self, setup):
        height, width = self.green.shape
        iy, ix = self._support.div(width, rounding_mode="floor"), self._support.remainder(width)
        y0, x0 = int(iy.min()), int(ix.min())
        h, w = int(iy.max()) - y0 + 1, int(ix.max()) - x0 + 1
        setup["support_rectangle"] = [y0, x0, h, w]
        setup["full_to_krylov_rows"] = self.green.n / self._support.numel()
        if not self.crop_support or (h, w) == (height, width):
            return
        self.local_support = (iy - y0) * w + ix - x0
        pad_y, pad_x = next_fast_len(2 * h - 1), next_fast_len(2 * w - 1)
        dy = torch.arange(1 - h, h, device=self.device)
        dx = torch.arange(1 - w, w, device=self.device)
        values = self.green.kernel[dy.remainder(self.green.pad[0])[:, None],
                                   dx.remainder(self.green.pad[1])[None, :]]
        kernel = self.green.kernel.new_zeros((pad_y, pad_x))
        kernel[dy.remainder(pad_y)[:, None], dx.remainder(pad_x)[None, :]] = values
        self.support_green = TorchGreen(kernel, (h, w), self.counts, device=self.device, dtype=self.dtype)
        setup["support_fft_shape"] = [h, w]
        setup["support_fft_pad"] = [pad_y, pad_x]

    def _auxiliary_cuda(self, value, *, adjoint, support=None):
        factor = self.factor
        start = perf_counter()
        self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
        with torch.cuda.stream(factor.stream):
            target, output, rhs_desc, result_desc = factor._dense_buffers(value.shape[1])
            if support is None:
                target.copy_(value.T)
            else:
                target.T.zero_().index_copy_(0, support, value)
            if adjoint:
                target.conj_physical_()
            factor._execute(_SOLVE, result_desc, rhs_desc)
            solution = output.T if support is None else output.T.index_select(0, support)
            # The result of the caller's diagonal product consumes this same-stream buffer.
            solution = solution.conj() if adjoint else solution
        self.counts["cudss_preconditioner_dispatch_wall_seconds"] += perf_counter() - start
        return solution

    def _auxiliary(self, value, *, adjoint, support=None):
        if hasattr(self.factor, "stream"):
            return self._auxiliary_cuda(value, adjoint=adjoint, support=support)
        start = perf_counter()
        host = value.detach().resolve_conj().cpu().numpy()
        if support is not None:
            local = host
            host = np.zeros((self.green.n, local.shape[1]), dtype=local.dtype)
            host[support.cpu().numpy()] = local
        result = self.factor.factor.solve(host, trans="H" if adjoint else "N")
        if support is not None:
            result = result[support.cpu().numpy()]
        self.counts["preconditioner_cpu_wall_seconds"] += perf_counter() - start
        self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
        return torch.as_tensor(result, dtype=value.dtype, device=value.device)

    def precondition(self, value, *, adjoint=False):
        if self.factor is None or not self.diagonal_shift:
            return super().precondition(value, adjoint=adjoint)
        weighted = self.material[:, None]
        if adjoint:
            return value - self.shift.conjugate() * self._auxiliary(weighted * value, adjoint=True)
        return value - self.shift * weighted * self._auxiliary(value, adjoint=False)

    def _restricted_gmres(self, rhs, initial, limit, maxiter, restart, check_every,
                          deadline, *, adjoint, from_incident):
        support, exterior = self._support, self._exterior
        material = self.support_material
        green = self.green if self.support_green is None else self.support_green
        local = support if self.local_support is None else self.local_support

        def embed(values, rows, indices):
            return values.new_zeros((rows, values.shape[1])).index_copy_(0, indices, values)

        def action(values):
            self.counts["support_original_adjoint_RHS" if adjoint else
                        "support_original_forward_RHS"] += values.shape[1]
            if adjoint:
                applied = green.adjoint(embed(material * values, green.n, local))
                return values - applied.index_select(0, local)
            applied = green.apply(embed(values, green.n, local))
            return values - material * applied.index_select(0, local)

        def precondition(values):
            if not self.diagonal_shift:
                return super(VolumeEngine, self).precondition(
                    embed(values, self.green.n, support), adjoint=adjoint).index_select(0, support)
            if adjoint:
                return values - self.shift.conjugate() * self._auxiliary(
                    material * values, adjoint=True, support=support)
            return values - self.shift * material * self._auxiliary(
                values, adjoint=False, support=support)

        target = rhs.index_select(0, support)
        outside = rhs.index_select(0, exterior)
        if not adjoint and not from_incident:
            # Arbitrary tangent RHS can activate pixels that are currently air.
            known = embed(outside, self.green.n, exterior)
            target = target + material * self.green.apply(known).index_select(0, support)
        seed = None if initial is None else initial.index_select(0, support)
        solution, iterations = _gmres(action, precondition, target, seed, limit, maxiter,
                                      restart, check_every, self.counts, deadline, right_preconditioning=True)
        full = embed(solution, self.green.n, support)
        if adjoint:
            extension = self.green.adjoint(embed(material * solution, self.green.n, support))
            outside = outside + extension.index_select(0, exterior)
        full.index_copy_(0, exterior, outside)
        self.counts["support_reduced_RHS"] += rhs.shape[1]
        # FullWaveSolver._solve still reapplies the lossless whole-grid operator.
        return full, iterations

    def close(self):
        closer = getattr(self.factor, "close", None)
        if closer is not None:
            closer()
