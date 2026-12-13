"""Audit frozen materials on the original equation and seal PP/TP predictions."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
import json

from run_fair import load_packet, write_json
import numpy as np


def make_model(calibration, n, cp, method):
    from fresnel_dbim import FresnelDBIM
    from gpu_backend import FrequencyBackends

    width = 16 if n == 24 else 8
    factory = FrequencyBackends(width, method, warm_ports=False, residual_refinement=True)
    return FresnelDBIM(calibration.geometry(n, .160, center_z_m=0.), calibration, factory,
                       xp=cp, reciprocal=True)


def audit(run, calibration, fit_keys, fit_wave, design, cp):
    from fresnel_dbim import save_predictions

    cache = {}
    tp = design[np.isin(design[:, 0], (7500, 7750, 8000)) & (design[:, 4] == 1)]
    if len(tp) != 6561:
        raise ValueError("Prediction design must contain three complete TP tones")
    for label in ("stage1", "budget210", "terminal"):
        folder = run / label
        if not (folder / "checkpoint.json").exists():
            continue
        if (folder / "audit.json").exists() and json.loads((folder / "audit.json").read_text())["qualified"]:
            continue
        checkpoint = json.loads((folder / "checkpoint.json").read_text())
        if (checkpoint["n"], checkpoint["width_mm"], checkpoint["center_z_mm"], checkpoint["calibration_id"]) != (
            24, 160, 0., calibration.id
        ):
            raise ValueError(f"Geometry or calibration mismatch: {folder}")
        if label == "budget210" and checkpoint["elapsed_s"] > 210.:
            raise ValueError(f"Late material entered the 210 s budget: {folder}")
        with np.load(folder / "material.npz", allow_pickle=False) as packet:
            material = packet["material"]
        if material.shape != (2, 24, 24, 24) or not np.all(np.isfinite(material)) or np.any(material[1]):
            raise ValueError(f"Expected original finite real material: {folder}")
        start = perf_counter()
        receipt = dict(qualified=False, endpoint=label, training24=None, tp24=None, tp48=None, recovery=[])
        problems = [("training24", 24, fit_keys), ("tp24", 24, tp), ("tp48", 48, tp)]
        fine = np.repeat(np.repeat(np.repeat(material, 2, axis=1), 2, axis=2), 2, axis=3)
        for name, n, keys in problems:
            sharing = next((r for r in cache.get(name, []) if np.array_equal(material, r[0])), None)
            if sharing is not None:
                _, pred, detail, source = sharing
                receipt.setdefault("reused_groups", {})[name] = source
            else:
                method = "jacobi_fast" if n == 24 else "jacobi_bicgstab"
                try:
                    model = make_model(calibration, n, cp, method)
                    pred, detail = model.predict(material if n == 24 else fine, keys, enforce_contract=name != "training24")
                except ArithmeticError as initial:
                    receipt["recovery"].append(dict(group=name, first_error=str(initial), retry="jacobi_long"))
                    del model
                    cp.get_default_memory_pool().free_all_blocks()
                    try:
                        model = make_model(calibration, n, cp, "jacobi_long")
                        pred, detail = model.predict(material if n == 24 else fine, keys, enforce_contract=name != "training24")
                    except ArithmeticError as final:
                        receipt["failure"] = {"group": name, "reason": str(final)}
                        break
                finally:
                    if "model" in locals():
                        del model
                    cp.get_default_memory_pool().free_all_blocks()
                cache.setdefault(name, []).append((material, pred, detail, label))
            worst = max(p["original_vie_residual_max"] for p in detail)
            if not 0 <= worst <= 1e-5:
                raise ArithmeticError(f"Original VIE residual {worst:.6g} exceeds 1e-5")
            save_predictions(folder / (name + ".npz"), keys, pred)
            receipt[name] = detail
            receipt[name + "_residual_max"] = worst
            if name == "training24":
                receipt["training24_rel_l2"] = float(np.linalg.norm(pred - fit_wave) / np.linalg.norm(fit_wave))
            print(f"{checkpoint['target']} {checkpoint['method']} {label} {name} residual {worst:.3g}", flush=True)
        receipt["elapsed_s"] = perf_counter() - start
        receipt["qualified"] = "failure" not in receipt
        audited = [receipt[f"{name}_residual_max"] for name, _, _ in problems if name + "_residual_max" in receipt]
        receipt["original_vie_max"] = max(audited, default=None)
        write_json(folder / "audit.json", receipt)
        if not receipt["qualified"]:
            print(f"Audit failed: {folder}: {receipt['failure']}", flush=True)


def main(args):
    sys.path.insert(0, str(args.refine.resolve().parent))
    sys.path.insert(0, str(args.refine.resolve()))
    import cupy as cp

    run = args.out / args.target / args.method
    if not (run / "fit.json").is_file():
        raise FileNotFoundError(run / "fit.json")
    audit(run, *load_packet(args.online, args.target), cp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--refine", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
