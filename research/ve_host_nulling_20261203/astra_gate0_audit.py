"""Independently recompute the training-port gates from sealed arrays."""
import argparse
import json
from pathlib import Path

import numpy as np


CASES = (
    "strong_weak__full", "strong_weak__half", "closed_shell__full",
    "closed_shell__half", "surrounded_columns__full", "ld26_shell_A_5f",
    "ld26_shell_B_high_5f",
)


def quadratic(fields, weight):
    return np.einsum("i,ia,ib->ab", weight / weight.sum(), fields.conj(), fields)


def subspace(fields, host, roi, rank):
    # Whiten the equation by Cholesky, then Euclidean-orthogonalize the result.
    h, w = quadratic(fields, host), quadratic(fields, roi)
    ridge = 0.01 * h.trace().real / h.shape[0]
    chol = np.linalg.cholesky(h + ridge * np.eye(len(h)))
    left = np.linalg.solve(chol, w)
    white = np.linalg.solve(chol, left.conj().T).conj().T
    _, vec = np.linalg.eigh(white)
    physical = np.linalg.solve(chol.conj().T, vec[:, :-rank - 1:-1])
    return np.linalg.qr(physical)[0]


def energy(y):
    return np.square(np.abs(y)).sum()


def relative_sinr(delta, leak, basis, sigma):
    r, nt = basis.shape[-1], delta.shape[-1]
    receiver_noise = delta.shape[1] * np.square(sigma).sum()
    untransformed = energy(delta) / (energy(leak) + nt * receiver_noise)
    transformed = energy(delta @ basis) / (energy(leak @ basis) + r * receiver_noise)
    return np.array([transformed / untransformed, transformed])


def upper_bound(delta, leak, sigma, rank):
    # Each frequency has a rank-r projector and equal source coefficient energy.
    sh = delta.conj().transpose(0, 2, 1) @ delta
    ih = leak.conj().transpose(0, 2, 1) @ leak
    ih += (delta.shape[1] * sigma**2)[:, None, None] * np.eye(delta.shape[-1])
    ratio = 0.
    for _ in range(200):
        q = np.linalg.eigh(sh - ratio * ih)[1][:, :, -rank:]
        new = (energy(delta @ q)
               / (energy(leak @ q) + rank * delta.shape[1] * np.square(sigma).sum()))
        if abs(new - ratio) < 1e-12 * (1 + new):
            return float(new)
        ratio = new
    raise ArithmeticError("trace quotient failed to converge")


def audit(base, case, reported):
    source = base / ("output" if case.startswith("ld26") else "")
    with np.load(source / "raw" / f"{case}.npz") as raw, \
         np.load(source / "online" / f"{case}.npz") as online, \
         np.load(base / "results" / f"{case}__beams.npz") as beams:
        tx, rx = raw["train_tx"], raw["train_rx"]
        def train(x):
            return x[..., rx, :][..., tx]
        delta = train(raw["positive_port"] - raw["host_port"])
        nband = len(delta)
        sigma = np.broadcast_to(raw["sigma"], (nband,))
        true_leak = train(raw["oracle_mismatch"][:2])
        blind_leak = train(raw["blind_mismatch"][:2])
        nominal = train(raw["host_port"] - raw["blind_port"])
        weak, host = raw["weak_weight"], raw["host_weight"]
        fit_roi, fit_host = online["blind_roi_weight"], online["blind_host_weight"]
        true_field = raw["oracle_u"][:, :, tx]
        estimated_field = online["blind_u_train"]
        full_dprime = np.sqrt(2 * energy(delta / sigma[:, None, None]))
        result = {}
        for rank in (1, 3):
            truth_q = np.array([subspace(u, host, weak, rank) for u in true_field])
            ideal = np.array([relative_sinr(delta, l, truth_q, sigma) for l in true_leak])
            item = {"ideal_min_gain_sinr": ideal.min(axis=0).tolist(),
                    "port_ceiling_noise_only": upper_bound(delta, np.zeros_like(delta), sigma, rank),
                    "port_ceiling_min_15": min(upper_bound(delta, l, sigma, rank) for l in true_leak)}
            oracle_ref = reported["ranks"][str(rank)]
            reference = oracle_ref["gate"]
            np.testing.assert_allclose(item["ideal_min_gain_sinr"],
                                       [reference["oracle_min_gain"], reference["oracle_min_sinr"]],
                                       rtol=2e-8)
            np.testing.assert_allclose(item["port_ceiling_min_15"],
                                       min(oracle_ref["port_oracle_absolute_upper"][1:3]),
                                       rtol=2e-8)
            if bool(online["fit_valid"]):
                q = np.array([subspace(u, fit_host, fit_roi, rank) for u in estimated_field])
                official = beams["A"][:, :, :rank]
                projector_error = max(np.linalg.norm(v @ v.conj().T - u @ u.conj().T)
                                      for v, u in zip(official, q, strict=True))
                if projector_error > 1e-8:
                    raise AssertionError((case, rank, projector_error))
                stresses = [nominal, *blind_leak, *true_leak]
                vals = np.array([relative_sinr(delta, l, q, sigma) for l in stresses])
                signature = (delta @ q) / sigma[:, None, None]
                dprime = np.sqrt(2 * energy(signature))
                assert dprime <= full_dprime + 1e-10
                np.testing.assert_allclose(vals.min(axis=0),
                                           [reference["blind_min_gain"], reference["blind_min_sinr"]],
                                           rtol=2e-8)
                item.update(blind_min_gain_sinr=vals.min(axis=0).tolist(),
                            blind_rank_projector_difference=float(projector_error),
                            full_dprime=float(full_dprime), selected_dprime=float(dprime),
                            template_information_fraction=float((dprime / full_dprime)**2))
            result[str(rank)] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    base = arguments.base
    reported = json.loads((base / "results/gate0_scores.json").read_text())["results"]
    print(json.dumps({name: audit(base, name, reported[name]) for name in CASES},
                     indent=2, ensure_ascii=False, allow_nan=False))
