"""Audit ranks, invariances and scalar-TM forward operators without eval inputs."""
from __future__ import annotations

import argparse
import hashlib

from run_track3 import ROOT, load_contract, save_json
from model import Acquisition, DiskPhysics, MaterialReadout
from subspaces import ThreeSpace, relative, scale_audit, skew
from vendor.cie_tsom_baseline import _readout

import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import linalg as la


def audit_operator(contract):
    rng = np.random.default_rng(16191)
    B = rng.normal(size=(64, 9)) + 1j * rng.normal(size=(64, 9))
    S = rng.normal(size=(12, 64)) + 1j * rng.normal(size=(12, 64))
    J = rng.normal(size=B.shape) + 1j * rng.normal(size=B.shape)
    u = rng.normal(size=B.shape) + 1j * rng.normal(size=B.shape)
    n, s = B.shape
    three = ThreeSpace(S, B)
    r = three.reciprocity
    H = B.conj().T @ B
    A = la.solve_sylvester(H.T, H, 2 * skew(J.T @ B))
    projected = r(J)
    physics = DiskPhysics((8, 8), 0.7, contract)
    G = physics.dense
    mask = rng.random((S.shape[0], s)) > 0.2
    v = rng.normal(size=mask.shape) + 1j * rng.normal(size=mask.shape)
    material = rng.uniform(0, 2, n)
    Jphys = physics.current(material, B)
    total = B + physics.apply(Jphys)
    pr = MaterialReadout(physics.reg, contract, n, Counter())
    weight = 1 / np.sum(abs(B) ** 2, axis=0)
    beta = 2.
    tiny = lambda m: physics.reg.evaluate(m)[:2]
    mat_ref, _ = _readout(J, total, material, beta, weight, 1., (pr.lo, pr.hi),
                          tiny, True, {"material_inner_maxiter": pr.inner_maxiter}, Counter())
    fitted = pr(J, total, material, beta, weight)
    # Control with a shared receive/illumination support and a well-conditioned map.
    colocated = ThreeSpace(S, S.T @ (rng.normal(size=(len(S), s)) + 1j * rng.normal(size=(len(S), s))))
    return {
        "probe": "8x8, deterministic complex random operators and 9 sources",
        "orthogonal_rec_vs_skew_sylvester": relative(projected - (J + B.conj() @ A), J),
        "projection_self_adjoint": float(abs(np.vdot(r(J), u) - np.vdot(J, r(u))) / (la.norm(J) * la.norm(u))),
        "projection_normal_orthogonality": float(abs(np.vdot(J - projected, r(u))) / (la.norm(J) * la.norm(u))),
        "disk_fft_vs_dense": relative(physics.apply(J) - G @ J, G @ J),
        "disk_fft_adjoint_vs_dense": relative(physics.apply(J, adjoint=True) - G.conj().T @ J, G.conj().T @ J),
        "green_transpose_symmetry": relative(G - G.T, G),
        "masked_ports_adjoint": float(abs(np.vdot(np.where(mask, S @ J, 0), v)
                                           - np.vdot(J, S.conj().T @ np.where(mask, v, 0))) /
                                      (la.norm(S @ J) * la.norm(v))),
        "original_physical_skew": relative(skew(Jphys.T @ B), Jphys.T @ B),
        "readout_vs_uncontracted_archived_readout": relative(fitted - mat_ref, mat_ref),
        "colocated_U_rank": colocated.U.shape[1],
        "colocated_dark_incident_relative": relative(colocated.dark_b, colocated.B),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c = load_contract()
    unit = audit_operator(c)
    save_json(args.out / "operator_checks.json", unit)
    for key, error in unit.items():
        if isinstance(error, float) and error > 1e-9:
            raise ValueError(f"{key} = {error:.4g} exceeds audit tolerance")
    if unit["colocated_U_rank"]:
        raise ValueError("The exact common dark space acquires spurious co-located rank")
    cases, cache = {}, {}
    for domain in ("synthetic", "measured"):
        for f in sorted((ROOT / "data" / domain / "train").glob("*.npz")):
            a = Acquisition.training(f)
            h = hashlib.sha256()
            for array in (a.S, a.B, a.mask):
                h.update(np.ascontiguousarray(array).view(np.uint8))
            k = (domain, h.hexdigest())
            if k not in cache:
                cache[k] = scale_audit(a.S, a.B, a.mask, a.shape, c["audit_fourier_radii"],
                                       c["basis_relative_tolerance"],
                                       c["spectrum_absolute_floors_relative_to_incident_norm"],
                                       domain == "measured")
            with np.load(f, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            cases[f"{domain}/{f.stem}"] = dict(cache[k], domain=domain, case=f.stem,
                geometry=meta.get("geometry", f.stem.split("__")[1]),
                object_id=meta.get("object_id", f.stem.split("__")[0]))
    save_json(args.out / "scale_audits.json", cases)
    print(f"{len(cases)} cases, {len(cache)} numerical array/mask signatures", flush=True)


if __name__ == "__main__":
    main()
