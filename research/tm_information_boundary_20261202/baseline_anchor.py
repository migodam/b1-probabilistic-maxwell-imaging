"""One-factor offline intervention replacing only Hard-CIE's frozen DPCS with a clean anchor."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .baseline_sweep import DEFAULT_INPUT, DEFAULT_OUTPUT, write_result
from .baseline_noise import noise_pair
from .baseline_methods import norm2, run_current_method
from .baseline_verify import _verified_row
from .specimens import render

import numpy as np


CASES = tuple(f"tm01__d{size}p0__a{aperture}__n25" for size in (4, 6) for aperture in (90, 180))


def material_metrics(m, truth):
    delta = m.reshape(truth.m.shape) - truth.m
    metrics = {"relative_l2": (norm2(delta) / norm2(truth.m))**0.5}
    for name in ("strong", "cavity", "background"):
        mask = getattr(truth, name)
        metrics[f"{name}_rms"] = float(np.sqrt(np.sum(mask * delta**2) / mask.sum()))
    return metrics


def run_pair(source, results_dir):
    op, y, obs, clean, _, closure = noise_pair(source)
    case = source.stem
    baseline_path = results_dir / "main" / case / "hard_cie.npz"
    baseline_meta = json.loads(baseline_path.with_suffix(".json").read_text())
    input_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if baseline_meta["source_sha256"] != input_hash or baseline_meta["side"] != op.side:
        raise ValueError(f"The noisy Hard-CIE baseline belongs to another physical contract at {case}")
    if baseline_meta["cpu_cap_s"] != 12.0:
        raise ValueError(f"The noisy Hard-CIE baseline has an unexpected CPU budget at {case}")

    treatment_path = results_dir / "clean_anchor" / case / "hard_cie.npz"
    if treatment_path.is_file() and treatment_path.with_suffix(".json").is_file():
        treatment_meta = json.loads(treatment_path.with_suffix(".json").read_text())
        if treatment_meta["source_sha256"] != input_hash:
            raise ValueError(f"Clean anchor replay uses another input version at {case}")
    else:
        result = run_current_method(
            op, y, "hard_cie", max_cpu=12.0, radius=obs["radius"], anchor_y=clean,
        )
        details = dict(
            **obs, determinate_anchor="clean_projection_intervention",
            clean_noise_pair_closure=closure,
        )
        treatment_meta = write_result(
            results_dir, result, y, details, "hard_cie", 12.0, "clean_anchor", op, input_hash,
        )

    _verified_row(treatment_path.with_suffix(".json"), y, input_hash, "clean_anchor")

    # The geometry is used only after the intervention and its original-frequency selection are sealed.
    truth = render("tm01", op.side)
    metrics = []
    for label, path, meta in (
        ("noisy_lock", baseline_path, baseline_meta),
        ("clean_lock", treatment_path, treatment_meta),
    ):
        with np.load(path, allow_pickle=False) as arrays:
            for endpoint in ("raw", "selected"):
                predicted = arrays[f"{endpoint}_data"]
                physical = norm2(predicted-y)**0.5 / norm2(y)**0.5
                metrics.append(dict(
                    obs_id=case, anchor=label, endpoint=endpoint,
                    cpu_s=meta["elapsed_cpu"], wall_s=meta["elapsed_wall"], updates=meta["updates"],
                    selected_step=meta["selected_step"], stop=meta["stop"],
                    auxiliary_raw_res=meta["native_rel_res"], physical_noisy_res=physical,
                    physical_clean_res=norm2(predicted-clean)**0.5 / norm2(clean)**0.5,
                    **material_metrics(arrays[f"{endpoint}_m"], truth),
                ))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = []
    for case in CASES:
        rows.extend(run_pair(args.input / f"{case}.npz", args.results))
        print(f"{case} clean current lock sealed and scored", flush=True)
    path = args.results / "hard_cie_clean_anchor.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    main()
