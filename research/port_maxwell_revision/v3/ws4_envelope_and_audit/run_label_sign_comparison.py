"""Compare sign decisions in the same normalized, noisy eigenbasis."""
from __future__ import annotations

import json
from pathlib import Path

import ws4_run_analysis as previous
import numpy as np


def aligned_signs(estimated, true_columns):
    overlaps = np.sum(estimated.conj() * true_columns, axis=0)
    signs = np.where(overlaps.real >= 0, 1, -1)
    return signs * signs[0]


def compare(frequency, trials=10):
    rows = []
    for n in (4, 16, 32, 64):
        identity, zero = np.eye(n), np.zeros((n, n))
        symplectic_form = np.block([[zero, identity], [-identity, zero]])
        for trial in range(trials):
            seed = (99000 if frequency == 6e9 else 71000) + 100 * n + trial
            offset = 11111 if frequency == 6e9 else 55555
            p = previous.make_pcb_problem(n, frequency, seed)
            network = p["n0"]
            rng = np.random.default_rng(seed + offset)
            y012, diagonal, bridge = p["y012"], p["y3_single"], p["y4"]
            wave = [
                previous.rf.action(network, y) + previous.sample_sym_noise(n, 1e-4, rng)
                for y in [*y012, diagonal, bridge]
            ]
            args = (y012, [diagonal], bridge, wave[:3], [wave[3]], wave[4])
            estimated, _ = previous.reciprocal_frame_multi_diag(*args)
            unassigned, _ = previous.reciprocal_frame_multi_diag(*args, oracle_signs=np.ones(n))
            columns = unassigned[n:, n:]
            scale = np.trace(-symplectic_form @ network.T @ symplectic_form @ network) / (2*n)
            true_columns = np.sqrt(-2 / scale) * network[n:, n:]
            signs = aligned_signs(columns, true_columns)
            aligned, _ = previous.reciprocal_frame_multi_diag(*args, oracle_signs=signs)
            inferred = aligned_signs(columns, estimated[n:, n:])
            clean_labels, _ = previous.reciprocal_frame_multi_diag(
                *args, oracle_pq=p["oracle_pq"], oracle_vec=p["oracle_vec"]
            )
            clean_scalar, _ = previous.reciprocal_frame_multi_diag(*args, oracle_pq=p["oracle_pq"])
            error = lambda frame: previous.eval_diff_err(frame, p["wave0"], p["wave1"], p["true_diff"])
            corr = np.abs(np.sum(columns.conj() * true_columns, axis=0)) / (
                np.linalg.norm(columns, axis=0) * np.linalg.norm(true_columns, axis=0)
            )
            rows.append({
                "frequency_hz": frequency, "ports": n, "seed": seed,
                "unconstrained_error": error(estimated),
                "nearest_sign_error": error(aligned),
                "true_three_scalar_states_error": error(clean_scalar),
                "true_scalar_and_label_steps_error": error(clean_labels),
                "different_signs": int(np.count_nonzero(inferred != signs)),
                "smallest_port_vector_cosine": float(np.min(corr)),
            })
    return rows


if __name__ == "__main__":
    rows = compare(425e6) + compare(6e9)
    summary = []
    for frequency in (425e6, 6e9):
        for n in (4, 16, 32, 64):
            selected = [r for r in rows if r["frequency_hz"] == frequency and r["ports"] == n]
            summary.append({
                "frequency_hz": frequency, "ports": n,
                **{k: float(np.median([100*r[k] for r in selected])) for k in selected[0] if k.endswith("_error")},
                "different_sign_cases": sum(r["different_signs"] > 0 for r in selected),
                "median_minimum_cosine": float(np.median([r["smallest_port_vector_cosine"] for r in selected])),
            })
    path = Path(__file__).with_name("label_sign_comparison.json")
    path.write_text(json.dumps({"summary_percent": summary, "trials": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
