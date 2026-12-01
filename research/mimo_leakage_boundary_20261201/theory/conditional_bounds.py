"""Evaluate direction bounds for two public, fixed 32-square TM specifications.

The inequalities cover continuous finite-dimensional nuisance boxes in exact
arithmetic.  Numerical constants use double precision, not interval-enclosed
Green kernels, spatial mesh error, or hardware calibration error.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "simulation")]
from diagnostic.design import (BANDS, GRADES, PORTS, WAVE_AMPLITUDE, annulus_fraction,
                               specimen, target_cells)
from loaded_vie import LoadedVIE, offdiag


def norm(x):
    return np.sqrt(sum(np.linalg.norm(i) ** 2 for i in x))


def target_data(side):
    spec = specimen(0)
    material = target_cells(LoadedVIE(side, BANDS[0]).disk, spec)
    difference = []
    for freq in BANDS:
        w = LoadedVIE(side, freq)
        difference.append(offdiag(w.setup(material).z - w.z0))
    scale = norm(difference)
    return material, [q / scale for q in difference], scale


def hidden_terms(w, interior, q):
    """All passive loads, including arbitrary dissipative coupled terminations."""
    z = w.setup(interior).z
    d, b = z[PORTS:, PORTS:], z[:PORTS, PORTS:]
    if not len(d):
        return dict(alpha_ohm=None, pointwise_norm_upper=0., center=0., radius=0.)
    alpha = np.linalg.eigvalsh((d + d.conj().T) / 2).min()
    if alpha <= 0:
        raise ValueError("The passive-loss floor is insufficient")
    k = b.T @ q.conj().T @ b
    return dict(alpha_ohm=float(alpha),
                pointwise_norm_upper=float(np.linalg.norm(b, 2) * np.linalg.norm(b) / alpha),
                center=float(-np.trace(k).real / (2 * alpha)),
                radius=float(np.linalg.norm(k, "nuc") / (2 * alpha)))


def shell_terms(w, interior, cap, q):
    ids = np.flatnonzero(cap)
    inner = np.flatnonzero(interior)
    order = np.r_[inner, ids]
    gi = w.green(order)
    n = len(inner)
    k = gi[n:, n:].copy()
    e = w.b[ids].copy()
    if n:
        x = interior[inner]
        zi = np.eye(n) - x[:, None] * gi[:n, :n]
        lu = lu_factor(zi, check_finite=False)
        e += gi[n:, :n] @ lu_solve(lu, x[:, None] * w.b[inner], check_finite=False)
        k += gi[n:, :n] @ lu_solve(lu, x[:, None] * gi[:n, n:], check_finite=False)
    weights = np.sqrt(cap[ids])
    a = weights[:, None] * e
    k = weights[:, None] * k * weights[None, :]
    t = np.linalg.norm(k, 2)
    # q is a dimensionless unit Frobenius receiver in the stacked two-band space.
    linear = np.real(-1j * w.disk.pulse * np.einsum("ij,ji->i", a @ q.conj().T, a.T))
    r = np.linalg.qr(a, mode="r")
    directional_nucleus = w.disk.pulse * np.linalg.norm(r @ q.conj().T @ r.T, "nuc")
    return dict(t=float(t), linear=linear,
                remainder_directional=(float(directional_nucleus * t / (1 - t)) if t < 1 else None),
                pointwise_norm_upper=(float(w.disk.pulse * np.linalg.norm(a, 2) *
                                      np.linalg.norm(a) / (1 - t)) if t < 1 else None))


def run():
    obj = specimen(0)
    side = 32
    target, direction, scale = target_data(side)
    output = []
    for grade in GRADES:
        arms = []
        if grade.kind == "shell":
            cap = grade.contrast * annulus_fraction(side, grade.thickness)
        for arm in [target, np.zeros_like(target)]:
            currents = []
            for freq, q in zip(BANDS, direction):
                w = LoadedVIE(side, freq, PORTS, obj.positions[:grade.count])
                vals = (shell_terms(w, arm, cap, q) if grade.kind == "shell"
                        else hidden_terms(w, arm, q))
                # The eight local series components each use the same physical
                # R,L,C at both bands. This norm upper relaxes that linkage.
                max_series = np.hypot(50., 140 * max(freq/BANDS[0], BANDS[0]/freq))
                bare = w.setup(arm).z[:PORTS, :PORTS]
                leak = vals["pointwise_norm_upper"]
                vals["Z_plus_50I_norm_upper_ohm"] = (None if leak is None else float(
                    np.linalg.norm(bare + 50*np.eye(PORTS), 2) + max_series + leak))
                currents.append(vals)
            if grade.kind == "shell":
                # A single real shell controls both frequencies. Sum the physical
                # first-order coefficients before taking the box support.
                first = sum(v.pop("linear") for v in currents)
                rs = [v["remainder_directional"] for v in currents]
                rem = None if None in rs else sum(rs)
                a_lower = None if rem is None else float(first.clip(max=0).sum() - rem)
                a_upper = None if rem is None else float(first.clip(min=0).sum() + rem)
            else:
                a_lower = float(sum(v["center"]-v["radius"] for v in currents))
                a_upper = float(sum(v["center"]+v["radius"] for v in currents))
            pu = [v["pointwise_norm_upper"] for v in currents]
            arms.append(dict(frequencies=currents, lower_signed=a_lower, upper_signed=a_upper,
                             nonlocal_upper_ohm=float(norm(pu)) if None not in pu else None))
        lower = (None if arms[0]["lower_signed"] is None or arms[1]["upper_signed"] is None
                 else max(0., scale + arms[0]["lower_signed"] - arms[1]["upper_signed"]))
        raw_lower = None
        if lower is not None:
            costs = [np.linalg.norm(q) * ap["Z_plus_50I_norm_upper_ohm"] *
                     am["Z_plus_50I_norm_upper_ohm"] / 100. for q, ap, am in
                     zip(direction, arms[0]["frequencies"], arms[1]["frequencies"])]
            raw_lower = float(WAVE_AMPLITUDE * lower / norm(costs))
        output.append(dict(grade=grade.name, arms=arms, fixed_public_target_scale_ohm=float(scale),
                           projected_pair_lower_ohm=lower,
                           matched_raw_pair_lower_sqrt_W=raw_lower,
                           projected_pair_lower_over_clean=None if lower is None else lower / scale))
    (HERE / "conditional_bounds.json").write_text(json.dumps(
        dict(side=side, public_specimen=0, rows=output), indent=2) + "\n")
    for v in output:
        print(v["grade"], v["projected_pair_lower_over_clean"], v["arms"][0]["nonlocal_upper_ohm"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
