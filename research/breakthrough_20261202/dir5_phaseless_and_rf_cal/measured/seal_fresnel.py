"""Freeze the completed, blind-selected Fresnel endpoint ledger before offline scoring."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from prepare_fresnel import HERE, save_json

ROUTES = {
    "amplitude_only": ("phaseless_csi", "phaseless_dbim", "phaseless_hard_cie",
                       "phaseless_som", "phaseless_soft_cie", "phaseless_soft_cie_amplitude"),
    "coherent_ceiling": ("coherent_dbim",),
    "blank_calibration_sensitivity": ("phaseless_dbim", "phaseless_soft_cie"),
}
ROOTS = {
    "amplitude_only": "measured_primary",
    "coherent_ceiling": "measured_coherent",
    "blank_calibration_sensitivity": "measured_blank_sensitivity",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, default=HERE)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "5a_online")
    parser.add_argument("--output", type=Path, default=HERE / "FRESNEL_PREDICTION_SEAL.json")
    parser.add_argument("--domains", nargs="+", choices=ROOTS, default=tuple(ROOTS))
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--without-amplitude-lift", action="store_true")
    parser.add_argument("--with-equal-cpu", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Seal already exists at {args.output}; use a new filename for a separate batch.")
    observations = json.loads((args.measured / "MANIFEST.json").read_text())["packs"]
    predictions, missing = [], []
    for observation in observations:
        domain, obs_id = observation["domain"], observation["obs_id"]
        if domain not in args.domains:
            continue
        if domain == "blank_calibration_sensitivity" and obs_id != (
            "fresnel_2005_FoamDielExtTM__6GHz__total_blank_coherent"
        ):
            continue
        jobs = [(route, route, ROOTS[domain]) for route in ROUTES[domain]]
        if args.without_amplitude_lift:
            jobs = [job for job in jobs if job[0] != "phaseless_soft_cie_amplitude"]
        if args.with_equal_cpu and obs_id == "fresnel_2005_FoamDielExtTM__2to8GHz_joint__total":
            pressure = ("phaseless_csi", "phaseless_dbim", "phaseless_soft_cie")
            jobs.extend((route, route + "_equal8s", "measured_equal_cpu_secondary") for route in pressure)
        for route, label, folder in jobs:
            endpoint = args.runs / folder / obs_id / route
            array_path, ledger_path = endpoint.with_suffix(".npz"), endpoint.with_suffix(".json")
            if not (array_path.is_file() and ledger_path.is_file()):
                missing.append({"obs_id": obs_id, "route": label})
                continue
            ledger = json.loads(ledger_path.read_text())
            expected_input = (args.measured / observation["path"]).resolve()
            if Path(ledger["input_file"]).resolve() != expected_input or ledger["arm"] != route:
                raise ValueError(f"Prediction ledger disagrees with frozen input/arm at {ledger_path}.")
            if ledger["max_original_equation_relative_residual"] > 1e-8:
                raise ValueError(f"Solver state failed its physical qualification at {ledger_path}.")
            accounting = {field: ledger[field] for field in (
                "parameters", "cpu_seconds", "wall_seconds", "selection_cpu_seconds",
                "runner_cpu_seconds", "runner_wall_seconds", "iterations", "stop", "counts",
                "selection", "max_original_equation_relative_residual",
            )}
            predictions.append(dict(obs_id=obs_id, route=label, path=str(array_path.resolve()),
                                    inverse_receipt=str(ledger_path.resolve()),
                                    bytes=array_path.stat().st_size, ledger=accounting))
    if missing and not args.allow_partial:
        counts = f"{len(predictions)} present, {len(missing)} pending"
        raise SystemExit(f"Prediction seal pending ({counts}); no offline data were read.")
    save_json(args.output, dict(
        predictions=predictions, missing=missing, expected=len(predictions)+len(missing),
        domains=args.domains, timestamp_utc=datetime.now(timezone.utc).isoformat(),
        selection_source="Training-only qualified full-wave objective recorded by the blind solver.",
    ))
    print(f"sealed={len(predictions)} missing={len(missing)} {args.output}")


if __name__ == "__main__":
    main()
