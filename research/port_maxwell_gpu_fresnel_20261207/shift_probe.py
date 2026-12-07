"""Matrix-free shift proposal and a replay of the archived 81-state 3D witness."""

import argparse
import json
from pathlib import Path

import numpy as np


def probe_coefficients(green_h, contrast_h, real_shift_h, probes):
    """Return column coefficients a, d, l, k, s for the exact directional gap."""
    weighted = contrast_h(probes)
    shifted = real_shift_h(weighted)
    green_weighted = green_h(weighted)
    a0 = probes + shifted
    c0 = green_weighted + shifted
    a = np.sum(abs(a0) ** 2, axis=0)
    d = a - np.sum(abs(c0) ** 2, axis=0)
    l = -np.imag(np.sum(a0.conj() * weighted, axis=0))
    k = np.sum(abs(weighted) ** 2, axis=0)
    s = l - np.imag(np.sum(weighted.conj() * green_weighted, axis=0))
    return a, d, l, k, s


def gap(coefficients, t):
    a, d, l, k, s = coefficients
    return (d + 2 * s * t) / (a + 2 * l * t + k * t * t)


def shared_shift(coefficients, cap):
    """Maximize the worst positive sampled gap on [0, cap]."""
    a, d, l, k, s = coefficients
    active = k > 0
    if not np.any(active):
        return 0.0

    def interval(q):
        if np.any((d - q * a)[~active] < 0):
            return None
        center = (s[active] - q * l[active]) / (q * k[active])
        radius_sq = center**2 + (d[active] - q * a[active]) / (q * k[active])
        if np.any(radius_sq < 0):
            return None
        radius = np.sqrt(radius_sq)
        lo = max(0.0, float(np.max(center - radius)))
        hi = min(cap, float(np.min(center + radius)))
        return (lo, hi) if lo <= hi else None

    low, high, best = 0.0, 1.0, 0.0
    for _ in range(28):
        mid = 0.5 * (low + high)
        feasible = interval(mid)
        if feasible is None:
            high = mid
        else:
            low = mid
            best = sum(feasible) / 2
    return best


def replay(archive):
    from scipy.sparse.linalg import gmres, LinearOperator

    with np.load(archive) as data:
        green, f, x = (data["d3_" + key] for key in ("green", "incident", "anchor_x"))
    no_shift = 0j
    c = 1 / 3
    identity = np.eye(len(x))

    def curves(contrast, shift):
        m = identity - contrast[:, None] * green
        a = 1 + contrast * shift
        rhs = contrast[:, None] * f
        right = LinearOperator(m.shape, matvec=lambda v: m @ (v / a), dtype=m.dtype)
        histories, terminal_residuals = [], []
        for column in rhs.T:
            history = []
            z, info = gmres(right, column, restart=24, maxiter=20, rtol=1e-5,
                            atol=0, callback_type="pr_norm", callback=history.append)
            true_residual = float(np.linalg.norm(column - m @ (z / a)) / np.linalg.norm(column))
            if info != 0 or true_residual > 1e-5:
                raise RuntimeError(f"Replay did not reach the original residual: {true_residual}")
            histories.append(history)
            terminal_residuals.append(true_residual)
        return histories, terminal_residuals

    probes = f / np.linalg.norm(f, axis=0)
    coeffs = probe_coefficients(lambda u: green.conj().T @ u, lambda u: x.conj()[:, None] * u,
                                lambda u: c * u, probes)
    cap = float(1 / np.max(abs(x / (1 + c * x))))
    t = shared_shift(coeffs, cap)
    shift = c - 1j * t
    a = identity + np.diag(x * shift)
    cb = x[:, None] * (green + shift * identity)
    expected = 1 - np.linalg.norm(cb.conj().T @ probes, axis=0)**2 / np.linalg.norm(a.conj().T @ probes, axis=0)**2
    direct_error = float(np.max(abs(expected - gap(coeffs, t))))
    if direct_error > 1e-12:
        raise RuntimeError(f"Probe gap and direct matrix disagree: {direct_error}")

    homogeneous = np.where(abs(x) > 0, 7.0, 0.0).astype(complex)
    control, _ = curves(homogeneous, no_shift)
    cases = {"unshifted": no_shift, "real_only": c, "sampled": shift}
    values = {}
    for label, preconditioner in cases.items():
        homo, homo_residual = curves(homogeneous, preconditioner)
        mixed, mixed_residual = curves(x, preconditioner)
        if any(len(a) != len(b) for a, b in zip(control, homo, strict=True)):
            raise RuntimeError("A uniform active contrast must produce the same state iterates")
        values[label] = {
            "homogeneous_iterations": list(map(len, homo)),
            "max_homogeneous_history_delta": float(np.max([np.max(abs(np.array(a) - b))
                                                            for a, b in zip(control, homo, strict=True)])),
            "heterogeneous_iterations": list(map(len, mixed)),
            "heterogeneous_original_residuals": mixed_residual,
            "homogeneous_original_residuals": homo_residual,
        }
    return {"kind": "archived_3d_fp64_cpu_algebra_replay", "n_state": len(x), "t_cap": cap,
            "sampled_t": t, "worst_probe_gap_real": float(np.min(gap(coeffs, 0))),
            "worst_probe_gap_selected": float(np.min(gap(coeffs, t))),
            "directional_identity_max_abs_error": direct_error, "solves": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(replay(args.archive), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
