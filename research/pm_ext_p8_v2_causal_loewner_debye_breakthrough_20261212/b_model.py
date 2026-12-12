"""P8-v2 open-field Maxwell adapter. Positive loss convention is exp(-i omega t).

The only material inside the VIE is chi=epsilon_r/BASE-1. All geometry
and Green kernels use the wavelength in the known bath at 3 GHz.
"""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "port_maxwell_highres_3d_benchmark_20261211"
RUN = ROOT / ".artifacts" / HERE.name / "b"
sys.path.insert(0, str(PARENT))
import contract
from physics import Fixture as ParentFixture

BASE = 16.
TAU = 13e-12
EPS0 = 8.8541878128e-12
CASES = ("d1", "d2", "d3", "d4", "u1", "u2", "u3", "u4")
FREQ = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.2)
_MPS = None
_reservation = None


def reserve_gpu():
    """The shared process-lifetime lock used by the project's Mac solvers."""
    global _reservation
    if _reservation is not None:
        return
    import fcntl
    directory = Path.home() / "Library" / "Caches" / "Inv_SLAM"
    directory.mkdir(parents=True, exist_ok=True)
    stream = (directory / "maxwell-heavy.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Waiting for the Inv_SLAM Maxwell lock", file=sys.stderr, flush=True)
        fcntl.flock(stream, fcntl.LOCK_EX)
    _reservation = stream


def debye(theta, f, tau=TAU):
    """Relative permittivity. f in GHz, tau in s, conductivity in S/m."""
    e_inf, delta, sigma = np.asarray(theta)
    w = 2 * np.pi * 1e9 * f
    return e_inf + delta / (1 - 1j * w * tau) + 1j * sigma / (w * EPS0)


def cole_cole(theta, f, tau, alpha):
    """e^(-i omega t), principal branch along the positive frequency axis."""
    e_inf, delta, sigma = np.asarray(theta)
    w = 2 * np.pi * 1e9 * f
    return e_inf + delta / (1 + (-1j * w * tau)**(1-alpha)) + 1j * sigma / (w * EPS0)


class _Complex:
    """Complex-contrast version retaining the parent's VIE and terminal solvers."""

    def __init__(self, n, freq, *, fine=False, held=False, fft_workers=1):
        super().__init__(n, freq, fine=fine, held=held, fft_workers=fft_workers)
        self.alpha = 1.

    def evaluate(self, chi, jac=False, *, selected=None, cache=None):
        """Return S, dS/dchi or None, cache, residual. Derivative has no Debye factors."""
        start = perf_counter()
        x = np.asarray(chi, dtype=np.complex128).reshape(-1)
        if x.size != self.voxels or not np.isfinite(x).all():
            raise ValueError(f"Expected {self.voxels} finite complex contrast values")
        self.ledger["evaluate_calls"] += 1
        self.ledger["jacobian_calls"] += int(jac)
        if selected is not None:
            indices = tuple(selected)
            if not indices or len(set(indices)) != len(indices) or any(
                    int(i) != i or i < 0 or i >= 16 for i in indices):
                raise ValueError("Selected training drives must be distinct indices in [0, 15]")
            return self._evaluate_selected(x, jac, tuple(map(int, indices)), cache, start)

        initial = None
        if cache is not None and cache.get("fixture") is self and "selected" not in cache:
            initial = cache["fields"]
        if initial is not None and np.array_equal(x, cache["x"]):
            fields, residuals, z = initial, cache["residuals"], cache["impedance"]
            self.ledger["same_state_cache_hits"] += 1
        elif not np.any(x):
            fields, residuals, z = self._B, np.zeros(self.ports), self._Z0
            self.ledger["vacuum_evaluations"] += 1
        else:
            fields, residuals = self._field_solutions(x, self._B, initial)
            polarization = x * fields.reshape(self.ports, 3, -1)
            z = self._Z0 + self.port_factor * (self._B128_t @ polarization.reshape(self.ports, -1).T)

        dz = None
        if jac:
            t = fields.reshape(self.ports, 3, -1).astype(np.complex128)
            # Isotropic reciprocity is a transpose, not a complex-adjoint product.
            dz = self.port_factor * np.einsum("rcv,scv->rsv", t, t, optimize=True)
        s, ds = self._terminal(z, dz)
        res = float(residuals.max())
        z16 = z[:16, :16]
        self.last_impedance = z
        self.last_audit = {
            "max_original_residual": res,
            "per_rhs_original_residuals": residuals.tolist(),
            "impedance_reciprocity": float(np.linalg.norm(z-z.T) / np.linalg.norm(z)),
            "main_min_hermitian_z": float(np.linalg.eigvalsh((z16+z16.conj().T) / 2)[0]),
            "main_spectral_norm_s": float(np.linalg.norm(s[:16, :16], 2)),
        }
        new_cache = dict(fixture=self, x=x.copy(), fields=fields, residuals=residuals, impedance=z)
        self.ledger["evaluate_wall_s"] += perf_counter() - start
        return s, ds, new_cache, res


class CPUFixture(_Complex, ParentFixture):
    device = "cpu"


def Fixture(n, freq, *, fine=False, held=False, fft_workers=1, device="cpu"):
    """CPU or MPS using a common complex-contrast adapter and NumPy outputs."""
    global _MPS
    if device == "cpu":
        cls = CPUFixture
    elif device == "mps":
        if _MPS is None:
            reserve_gpu()
            import torch
            torch.set_num_threads(1)
            from mps_physics import MPSFixture
            class GPUFixture(_Complex, MPSFixture):
                device = "mps"

                def _field_solutions(self, x, source, initial, *, matched=False):
                    n_fallback = self.ledger["mps_cpu_fallback_calls"]
                    fields, residuals = super()._field_solutions(x, source, initial, matched=matched)
                    if self.ledger["mps_cpu_fallback_calls"] > n_fallback:
                        residuals = self._cpu_original(x, source, fields, matched)
                        self.ledger["p8_cpu_reaudit_rhs"] += len(fields)
                        if not np.isfinite(residuals).all() or residuals.max() > 3e-6:
                            raise ArithmeticError(f"Original residual after CPU fallback {residuals.max():.3g}")
                    return fields, residuals
            _MPS = GPUFixture
        cls = _MPS
    else:
        raise ValueError(device)
    return cls(n, freq, fine=fine, held=held, fft_workers=fft_workers)


def ensure_design():
    """Freeze original code indices, regenerate nominal switch impedances only."""
    path = RUN / "legal/design.npz"
    if not path.exists():
        old = ROOT / ".artifacts" / "pm_ext_p8_causal_loewner_debye_20261212" / "b/legal/design.npz"
        if not old.exists():
            old = ROOT / ".artifacts" / PARENT.name / "legal/design.npz"
        with np.load(old) as prior:
            codes = prior["codes"]
        gamma = np.array([contract.load_states(codes, f) for f in FREQ])
        background = np.array([Fixture(16, f).background_S for f in FREQ[:-1]])
        contract.write_npz(path, frequency_ghz=FREQ[:-1], hold_frequency_ghz=FREQ[-1], codes=codes,
                           gamma=gamma, background_s=background, n=16, n_truth=32)
    with np.load(path) as design:
        codes = design["codes"]
        assert codes.shape == (24, 12) and np.all(np.isin(codes, [0,1,2]))
        np.testing.assert_array_equal(np.r_[design["frequency_ghz"],design["hold_frequency_ghz"]], FREQ)
        for i, f in enumerate(FREQ):
            np.testing.assert_allclose(design["gamma"][i], contract.load_states(codes, f))
        assert np.max(np.abs(design["gamma"])) < 1.
    return codes
