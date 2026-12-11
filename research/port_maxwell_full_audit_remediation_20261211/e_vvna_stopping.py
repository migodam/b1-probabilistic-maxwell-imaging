"""Compare direct and passive two-stage imaging after extending both stages together."""

import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name / "stopping"
SUMMARY = "e_vvna_both_stages.csv"
sys.path.insert(0, str(ROOT / "research/port_maxwell_vvna_strong_controls_20261210"))

import campaign as archive
from estimators import fit_stage2
import numpy as np
import score as scoring
from threadpoolctl import threadpool_limits


GEOMETRY = "closed_modal"
SNRS = (70, 75)
METHODS = ("pm_one_stage", "vvna_passive", "vvna_passive_cov")
MATERIAL = 200
NETWORK = 240


def options(condition):
    for index in range(6):
        case = archive.Case(GEOMETRY, condition, index)
        rotated = METHODS[index % len(METHODS):] + METHODS[:index % len(METHODS)]
        for arm in rotated:
            yield case, arm


def fit_path(case, method):
    return OUT / f"{case.condition}_{case.index:02d}_{method}.npz"


def paid_fit():
    study = archive.open_legal(archive.PARENT_ART, GEOMETRY)
    expected = (6, 12, False)
    key_values = tuple(study.contract[k] for k in ("coarse_n", "fine_n", "model_matched"))
    if key_values != expected:
        raise ValueError(f"Unexpected data contract: {key_values}")
    OUT.mkdir(parents=True, exist_ok=True)
    for snr in SNRS:
        condition = f"p4_k20_s{snr}_r2_l1"
        for case, method in options(condition):
            output = fit_path(case, method)
            if output.exists():
                continue
            try:
                if method == "pm_one_stage":
                    fit = archive.baseline(study, case, method, material_evals=MATERIAL)
                else:
                    active, gamma, data, sigma, _ = archive.observation(study, case)
                    stage = archive.get_stage(study, case, OUT, passive=True, cache=False, extended=True)
                    result = fit_stage2(study.model, stage, active, gamma, data, sigma=sigma, method=method,
                                        damping="exact", lam=1., max_seconds=archive.MAX_SECONDS, max_nfev=MATERIAL)
                    fit = archive.record_result(result, active, gamma, data, sigma, study.model, study.setup_seconds, MATERIAL)
                receipt = json.loads(fit["receipt"].item())
                archive.save_npz(output, fit)
                print(f"{output.name}: material {receipt['nfev']}, stage1 {receipt.get('stage1_nfev', '–')}, "
                      f"wall {receipt['solver_seconds']:.3f}", flush=True)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                output.with_suffix(".error.json").write_text(json.dumps(dict(error=str(error), method=method,
                                                                            condition=condition, object=case.index)))
                print(f"Failed {output.name}: {error}", flush=True)


def score():
    scoring.initialize(archive.PARENT_ART, GEOMETRY, OUT)
    _, _, contract, legal, sealed, holdout, volume, _, _ = scoring.SCORE_STATE
    rows = []
    for snr in SNRS:
        condition = f"p4_k20_s{snr}_r2_l1"
        for case, method in options(condition):
            output = fit_path(case, method)
            row = dict(snr=snr, object_id=str(legal["objects"][case.index]), method=method,
                       observation_id=f"{legal['objects'][case.index]}/closed_modal/{condition}",
                       network_limit=NETWORK if method.startswith("vvna") else None, material_limit=MATERIAL,
                       compute_cap_s=archive.MAX_SECONDS, acquisition_seconds=contract["conditions"][condition]["time_s"])
            if not output.exists():
                failure = output.with_suffix(".error.json")
                if not failure.exists():
                    raise RuntimeError(f"Endpoint missing for {output.name}")
                rows.append(dict(row, reason=json.loads(failure.read_text())["error"], scored=False))
                continue
            fit, receipt = scoring.read_result(output)
            data = legal[f"{condition}_raw"][case.index]
            metrics, material, h1, h2 = scoring.measures(case, fit, data, legal, sealed, holdout, volume)
            fields = ("solver_seconds", "stage1_seconds", "stage1_nfev", "stage1_stop", "stage2_seconds",
                      "prefix_time", "nfev", "stop", "shared_setup_seconds", "prefix_fallback", "success", "data_sse")
            archive.save_npz(output.with_suffix(".holdout.npz"), dict(h1=h1, h2=h2, material=material))
            rows.append(dict(row, scored=True, **{key: receipt.get(key) for key in fields}, **metrics))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "evidence" / SUMMARY).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "all"), default="all", nargs="?")
    parser.add_argument("--later-host-replay", action="store_true", help="Keep a separate pass after other audit jobs finish")
    args = parser.parse_args()
    if args.later_host_replay:
        OUT = OUT.with_name("stopping_replay")
        SUMMARY = "e_vvna_both_stages_repeat.csv"
    with threadpool_limits(limits=1):
        if args.stage in ("fit", "all"):
            paid_fit()
        if args.stage in ("score", "all"):
            score()
