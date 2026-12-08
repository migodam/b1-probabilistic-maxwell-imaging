"""Replay the common-contract TSOM / CIE-TSOM update with torch.func.

The source is the repository's source-audited ``cie_tsom_baseline.run_cie``.
This fixed single-stage, real-material replay removes its outer stopping and
candidate-selection logic so every arm follows a matched number of updates.
No candidate readout or true material is used by the iteration.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd
import torch


def _complex(value):
    return torch.as_tensor(value, dtype=torch.complex128, device="cpu")


def _real(value):
    return torch.as_tensor(value, dtype=torch.float64, device="cpu")


def _abs2(value):
    return value.real.square() + value.imag.square()


def _divide(numerator, denominator, default, floor):
    valid = denominator > floor
    safe = torch.where(valid, denominator, 1.)
    return torch.where(valid, numerator / safe, default)


@dataclass(frozen=True)
class Geometry:
    shape: tuple
    mf: int
    apcs_rank: int
    B: torch.Tensor
    S: torch.Tensor
    U: torch.Tensor
    GU: torch.Tensor
    SU: torch.Tensor
    Vd: torch.Tensor
    GVd: torch.Tensor
    SVd: torch.Tensor
    U_d: torch.Tensor
    sigma_d: torch.Tensor


def build_geometry(B, S, green, shape, mf, dpcs_rank):
    """Freeze receiver SVD and projected Fourier coefficients.

    ``green`` applies the original internal Green operator to an (N, q) array.
    Use a padded spatial FFT so the replay never stores an N-by-N Green matrix.
    The projected Fourier columns keep their original metric for PR-CG.
    """
    B, S = np.asarray(B, np.complex128), np.asarray(S, np.complex128)
    shape = tuple(int(v) for v in shape)
    if len(shape) != 2 or not 1 <= mf <= min(shape) // 2:
        raise ValueError("The four-corner Fourier mask must fit the physical grid")
    size = int(np.prod(shape))
    if B.shape[0] != size or S.shape[1] != size:
        raise ValueError("Incident and receiver operators must use the same grid")
    ur, sigma, vh = svd(S, full_matrices=False, check_finite=False)
    if not 0 <= dpcs_rank <= len(sigma):
        raise ValueError("Invalid deterministic receiver rank")
    if dpcs_rank and sigma[dpcs_rank - 1] <= np.finfo(float).eps * max(S.shape) * sigma[0]:
        raise ValueError("The deterministic current would invert a numerical null mode")
    vd = vh[:dpcs_rank].conj().T
    axes = [np.unique(np.r_[np.arange(mf), np.arange(s - mf, s)]) for s in shape]
    indices = np.array(np.meshgrid(*axes, indexing="ij")).reshape(2, -1).T
    grid = np.indices(shape).reshape(2, -1).T
    basis = np.exp(2j * np.pi * ((grid / np.array(shape)) @ indices.T)) / np.sqrt(size)
    projected = basis - vd @ (vd.conj().T @ basis)
    # Same roundoff cleanup as fourier_apcs(). The right singular vectors return
    # the columns to native Fourier coordinates before the algorithm uses them.
    left, values, right = svd(projected, full_matrices=False, check_finite=False)
    keep = values > max(projected.shape) * np.finfo(float).eps * max(float(values[0]), 1.)
    u = (left[:, keep] * values[keep]) @ right[keep]
    gu, gvd = green(u), green(vd) if dpcs_rank else vd.copy()
    return Geometry(shape, mf, int(keep.sum()), _complex(B), _complex(S),
                    _complex(u), _complex(gu), _complex(S @ u), _complex(vd),
                    _complex(gvd), _complex(S @ vd), _complex(ur[:, :dpcs_rank]),
                    _real(sigma[:dpcs_rank]))


class Update:
    """Native Fourier/PR state (x, A, previous gradient, previous direction).

    At fixed Y the deterministic current cannot vary on this state space. The
    optional ``deterministic`` coefficient offset exposes an off-manifold
    probe. On each step that uses it, J_d, G J_d and S J_d include the offset;
    the returned state still belongs to the original fixed-Y coordinate space.
    """

    def __init__(self, geometry, Y, m0, beta=None, bounds=(0., 8.), wd=None, ws=None, rho=1.):
        self.geometry = geometry
        self.Y = _complex(Y)
        self.beta = beta
        self.rho = rho
        self.m0 = _real(m0).broadcast_to((geometry.B.shape[0],))
        self.lo, self.hi = (_real(a).broadcast_to(self.m0.shape) for a in bounds)
        if torch.any(self.lo > self.hi) or torch.any((self.m0 < self.lo) | (self.m0 > self.hi)):
            raise ValueError("The initial material must belong to the common material box")
        if beta is not None and (beta <= 0 or torch.any(1 + beta * self.lo <= 0)):
            raise ValueError("CIE requires positive beta on a pole-free material branch")
        if self.Y.shape != (geometry.S.shape[0], geometry.B.shape[1]) or rho <= 0:
            raise ValueError("Inconsistent measurement shape or state weight")
        sources = geometry.B.shape[1]
        self.wd = self._weights(wd, self.Y, sources)
        self.ws = self._weights(ws, geometry.B, sources)
        self._anchor = self._anchors(self.Y)
        self._U_H = geometry.U.mH.contiguous()
        self._GU_H = geometry.GU.mH.contiguous()
        self._SU_H = geometry.SU.mH.contiguous()
        if beta is not None:
            self._lo_beta = beta * self.lo / (1 + beta * self.lo)
            self._hi_beta = beta * self.hi / (1 + beta * self.hi)

    @staticmethod
    def _weights(weights, default_waves, sources):
        if weights is None:
            weights = _abs2(default_waves).sum(dim=0).clamp_min(1e-300).reciprocal()
        weights = _real(weights).broadcast_to((sources,))
        if torch.any(weights <= 0) or not torch.all(torch.isfinite(weights)):
            raise ValueError("Source weights must be finite and positive")
        return weights

    def _anchors(self, Y, deterministic=None):
        g = self.geometry
        coeff = (g.U_d.mH @ Y) / g.sigma_d[:, None]
        if deterministic is not None:
            coeff = coeff + deterministic
        return g.Vd @ coeff, g.GVd @ coeff, g.SVd @ coeff

    def initial(self):
        g = self.geometry
        zero = torch.zeros((g.U.shape[1], g.B.shape[1]), dtype=torch.complex128)
        return self.m0.clone(), zero, zero.clone(), zero.clone()

    def observe(self, state, Y=None, deterministic=None):
        """Read physical material, contrast current and internal total field."""
        x, a, _, _ = state
        g = self.geometry
        use_y = self.Y if Y is None else Y
        jd, gjd, _ = self._anchor if Y is None and deterministic is None else self._anchors(use_y, deterministic)
        return x, jd + g.U @ a, g.B + gjd + g.GU @ a

    def _readout(self, current, field, x):
        beta = self.beta
        lower, upper = self.lo, self.hi
        target, wave, previous = current, field, x
        if beta is not None:
            target, wave = beta * current, field + beta * current
            previous = beta * x / (1 + beta * x)
            lower, upper = self._lo_beta, self._hi_beta
        energy = (_abs2(wave) * self.ws).sum(dim=1)
        numerator = ((wave.conj() * target).real * self.ws).sum(dim=1)
        raw = _divide(numerator, energy, previous, torch.finfo(torch.float64).tiny)
        fitted = torch.clamp(raw, lower, upper)
        if beta is not None:
            fitted = fitted / (beta * (1 - fitted))
        return torch.clamp(fitted, self.lo, self.hi), raw, energy, lower, upper

    def _step(self, state, Y, anchors, first, damping, collect):
        x, a, previous_grad, previous_dir = state
        g = self.geometry
        jd, gjd, sjd = anchors
        current, field = jd + g.U @ a, g.B + gjd + g.GU @ a
        data_residual = sjd - Y + g.SU @ a
        # CIE state residual is W*(J - x*E) with W=beta/(1+beta*x).
        # The value and adjoint below give H^H H without forming H per step.
        material = x[:, None]
        weight = 1. if self.beta is None else self.beta / (1 + self.beta * material)
        state_residual = weight * (current - material * field)
        dual = weight * state_residual
        grad = ((self._SU_H @ data_residual) * self.wd
                + (self._U_H @ dual - self._GU_H @ (material * dual)) * (self.rho * self.ws))
        if first:
            pr_raw = torch.zeros_like(self.wd)
            direction = -grad
        else:
            pr_raw = ((grad.conj() * (grad - previous_grad)).real.sum(dim=0)
                      / _abs2(previous_grad).sum(dim=0).clamp_min(1e-300))
            direction = -grad + previous_dir * pr_raw.clamp_min(0.)
        restart = (grad.conj() * direction).real.sum(dim=0) >= 0
        direction = torch.where(restart[None, :], -grad, direction)
        dj, de = g.U @ direction, g.GU @ direction
        dd, dr = g.SU @ direction, weight * (dj - material * de)
        numerator = -(grad.conj() * direction).real.sum(dim=0)
        denominator = self.wd * _abs2(dd).sum(dim=0) + self.rho * self.ws * _abs2(dr).sum(dim=0)
        alpha = _divide(numerator, denominator, 0., 1e-300)
        step_length = alpha * damping
        change = direction * step_length
        next_current, next_field = current + dj * step_length, field + de * step_length
        new_x, raw, energy, lower, upper = self._readout(
            next_current, next_field, x,
        )
        next_state = new_x, a + change, grad, direction
        if not collect:
            return next_state
        return next_state, dict(
            alpha=alpha, step_length=step_length, pr_raw=pr_raw, pr_plus=pr_raw.clamp_min(0.),
            restart=restart, clip_lower=raw <= lower, clip_upper=raw >= upper,
            raw_readout=raw, readout_energy=energy,
            current=next_current, field=next_field, data_residual=data_residual + dd * step_length,
            maxwell_before_current=torch.linalg.vector_norm(current - material * field),
            maxwell_before_material=torch.linalg.vector_norm(next_current - material * next_field),
            maxwell_after_material=torch.linalg.vector_norm(next_current - new_x[:, None] * next_field),
            coefficient_relative_change_squared=(
                _abs2(change).sum(dim=0) / _abs2(a).sum(dim=0).clamp_min(1e-300)
            ).mean(),
        )

    def step(self, state, first=False, damping=1., deterministic=None):
        anchors = self._anchor if deterministic is None else self._anchors(self.Y, deterministic)
        return self._step(state, self.Y, anchors, first, damping, False)

    def step_y(self, state, Y, first=False, damping=1.):
        """Differentiate the shared noisy datum and its deterministic anchor."""
        return self._step(state, Y, self._anchors(Y), first, damping, False)

    def step_with_info(self, state, first=False, damping=1., deterministic=None):
        anchors = self._anchor if deterministic is None else self._anchors(self.Y, deterministic)
        return self._step(state, self.Y, anchors, first, damping, True)

    def update_info(self, state, first=False, damping=1.):
        return self.step_with_info(state, first, damping)[1]

    def metrics(self, state, Y=None):
        x, current, field = self.observe(state, Y)
        g = self.geometry
        Y = self.Y if Y is None else Y
        difference = g.S @ current - Y
        source_rhs = x[:, None] * field
        mismatch = current - source_rhs
        adjusted = mismatch if self.beta is None else self.beta * mismatch / (1 + self.beta * x[:, None])
        y_scale = torch.linalg.vector_norm(Y).clamp_min(1e-300)
        j_scale = torch.linalg.vector_norm(current).clamp_min(1e-300)
        return dict(data_residual=torch.linalg.vector_norm(difference) / y_scale,
                    maxwell_residual=torch.linalg.vector_norm(mismatch) / j_scale,
                    data_term=.5 * (_abs2(difference) * self.wd).sum(),
                    state_term=.5 * self.rho * (_abs2(adjusted) * self.ws).sum())


def verify_parent_replay(reference):
    """Compare states and logged costs through both original solver branches.

    ``reference`` may point to the original ``cie_tsom_baseline.py`` in a
    complete laboratory checkout. This synthetic operator fixture is solely a
    numerical implementation check and supplies no scientific observations.
    """
    from importlib.util import module_from_spec, spec_from_file_location
    from types import SimpleNamespace

    spec = spec_from_file_location("historical_cie_tsom", reference)
    historical = module_from_spec(spec)
    spec.loader.exec_module(historical)
    rng = np.random.default_rng(324)

    def sample(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    n, ns, nr = 64, 3, 8
    green = .008 * sample((n, n))
    incident, s = sample((n, ns)), sample((nr, n)) / np.sqrt(n)
    y = s @ np.linalg.solve(np.eye(n) - green, incident)
    m0 = np.full(n, .05)
    shape = (8, 8)
    scene = SimpleNamespace(G=green, E=incident, S=s, shape=shape)
    scene.state = lambda m: {"Y": s @ (m[:, None] * np.linalg.solve(
        np.eye(n) - green * m[None, :], incident,
    ))}
    geometry = build_geometry(incident, s, green.__matmul__, shape, mf=2, dpcs_rank=5)
    errors = {}
    for method, beta in (("tsom", None), ("cie", .65)):
        op = Update(geometry, y, m0, beta, bounds=(0., 8.))
        state = op.initial()
        errors[method] = 0.
        for index in range(9):
            state, info = op.step_with_info(state, first=index == 0)
            reference_run = historical.run_cie(scene, y, m0, dict(
                method=method, dpcs_rank=5, material_box=(0., 8.),
                stages=[dict(mf=2, beta=beta, maxiter=index + 1)], coefficient_tol=0.,
                data_weights=op.wd.numpy(), state_weights=op.ws.numpy(), sourcewise_cg=True,
            ))
            diff = float(np.max(np.abs(state[0].numpy() - reference_run["last_joint_m"])))
            errors[method] = max(errors[method], diff)
            metrics, row = op.metrics(state), reference_run["history"][-2]
            for key, observed in (("data_term", metrics["data_term"]),
                                  ("state_term_current", metrics["state_term"])):
                np.testing.assert_allclose(float(observed), row[key], atol=1e-13, rtol=1e-11)
            if index:
                np.testing.assert_allclose(float(info["coefficient_relative_change_squared"]),
                                           row["coefficient_relative_change_squared"], atol=1e-13, rtol=1e-11)
        if errors[method] > 1e-11:
            raise AssertionError(f"{method} material replay error {errors[method]}")
    return errors


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, help="Path to the historical cie_tsom_baseline.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify_parent_replay(args.replay), indent=2))
