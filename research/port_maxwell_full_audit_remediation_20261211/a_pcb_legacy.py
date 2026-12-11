"""Refit the published 4 GHz 2-port points from the original archived raw waves."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "port_maxwell_regime3_dispersive_closure_20261209"))
import imaging_fit as fit
import imaging_model as old
import imaging_score as score

DEST = HERE.parents[1] / ".artifacts" / HERE.name / "a_pcb" / "legacy"
EVIDENCE = HERE / "evidence"
CELLS = (("zero", "coupon"), ("zero", "characterized"), ("cap_020", "coupon"),
         ("cap_020", "characterized"), ("cap_100", "coupon"), ("cap_100", "characterized"))


def one(job):
    ni, ci, specimen, method = job
    _, legal, characterized, model, material = fit.STATE
    path = DEST / f"low__{legal['case'][ci]}__{method}__{specimen:02d}.npz"
    if not path.exists():
        arrays, receipt = fit.native_pcb(legal, characterized, model, material, ci, ni, specimen, method)
        old.save_npz(path, **arrays, receipt=np.asarray(json.dumps(receipt)))
    return path


def run(work, workers):
    DEST.mkdir(parents=True, exist_ok=True)
    legal = fit.get_arrays(work / "imaging_legal.npz")
    circuit = fit.get_arrays(work / "imaging_sealed.npz")
    ni = list(legal["noise_id"]).index("low")
    cases = list(legal["case"])
    jobs = [(ni, cases.index(case), specimen, method) for case, method in CELLS for specimen in range(6)]
    with ProcessPoolExecutor(max_workers=workers, initializer=fit.initialize, initargs=(work, True)) as pool:
        paths = list(pool.map(one, jobs))
    sealed = fit.get_arrays(old.PEC / "evidence" / "sealed_3d.npz")
    holdouts = score.Holdouts("3d", 6, sealed)
    spacing = np.diff(fit.get_arrays(old.PEC / "evidence" / "legal_3d.npz")["axes"], axis=1).mean(axis=1)
    rows = []
    for job, path in zip(jobs, paths, strict=True):
        ni, ci, i, method = job
        prior = fit.get_arrays(work / "fit" / path.name)
        rerun = fit.get_arrays(path)
        row, _ = score.score_one(rerun, ni, ci, i, method, legal, circuit, sealed, holdouts, float(np.prod(spacing)))
        row.update(observation_id=f"pmr3c09_3d_{i+1:02d}__f4000_{'bracket' if work.name.endswith('bracket') else 'main'}_low_{cases[ci]}",
                   archived_material_max_abs=float(np.max(np.abs(rerun["x"] - prior["x"]))),
                   archived_p_prediction_max_abs=float(np.max(np.abs(rerun["train_pred"] - prior["train_pred"]))),
                   original_stop=json.loads(prior["receipt"].item())["stop"],
                   measured_target_noise_rms=score.rms(score.upper(legal["target"][ni, ci, i] - circuit["target_clean"][ci, i])),
                   measured_blank_noise_rms=score.rms(score.upper(legal["blank"][ni, ci, i] - circuit["blank_clean"][ci])))
        rows.append(row)
    score.paired(rows)
    score.save_csv(EVIDENCE / "a_legacy_objects.csv", rows)
    score.save_csv(EVIDENCE / "a_legacy_conditions.csv", score.summarize(rows))
    print([(r["case"], r["method"], r["median_rel_l2"], r["median_iou"], r["worst_pct"])
           for r in score.summarize(rows)], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    run(args.work or old.WORK, args.workers)
