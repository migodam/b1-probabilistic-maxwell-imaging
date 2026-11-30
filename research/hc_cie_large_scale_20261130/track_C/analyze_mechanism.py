"""Separate interior amplitude from background and auxiliary-current fit."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_track_c import LEARNED, MEASURED, METHODS, NATIVE, csv_rows, median, write_rows
from audit_layers import CASES
from baseline_eval import _file_record, request_paths
from campaign_inputs import load_truth
from eval_inputs import dump_json
import json


HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "predictions_cuda"


def signed_inside(arm, key, truth, host):
    _, path = request_paths(PREDICTIONS, key, arm, "cuda_graph")
    with np.load(path, allow_pickle=False) as bundle:
        m = bundle["material"].ravel().astype(np.float64)
    target = truth.reshape(-1).astype(np.float64)
    use = target > (host + .5) if host > 0. else target > .1 * target.max()
    x, goal = m[use] - host, target[use] - host
    return float(np.dot(x, goal) / np.dot(goal, goal))


def trace(key, arm):
    receipt, payload = request_paths(PREDICTIONS, key, arm, "cuda_graph")
    desc = json.loads(receipt.read_text())
    with np.load(payload, allow_pickle=False) as b:
        values = b["layer_trace"].astype(np.float64)
    lookup = {k: i for i, k in enumerate(desc["trace_fields"])}
    return desc["selected_endpoint"], values[:, lookup["aux_relative_data"]]


def main():
    seal = json.loads((HERE / "PREDICTION_SEAL.json").read_text())
    if seal["public_manifest"] != _file_record(HERE / "PUBLIC_MANIFEST.json"):
        raise ValueError("Require the actual full seal prior to opening GT")
    r = csv_rows(HERE / "offline/scores.csv")
    scores = {(v["obs_key"], v["arm"]): v for v in r}
    assert len(scores) == 1068
    readouts = defaultdict(lambda: defaultdict(list))
    table = []
    for key in NATIVE:
        true = load_truth(key)
        host = .1 if key.startswith(("r13_", "r14_")) else 0.
        for arm in METHODS:
            rec = scores[key, arm]
            unit = rec["material_unit"]
            coeff = signed_inside(arm, key, true, host)
            readouts[arm][unit].append(coeff)
            table.append(dict(obs_key=key, arm=arm, material_unit=unit, signed_target_aligned_gain=coeff))
    summary = {}
    for arm, units in readouts.items():
        gains = [float(np.mean(v)) for v in units.values()]
        summary[arm] = dict(
            median_target_aligned_gain=median(gains), below_half=int(np.count_nonzero(np.asarray(gains) < .5)),
            objects=len(gains))
    layer_rows = csv_rows(HERE / "offline/layers.csv")
    exact = {(r["obs_key"], r["arm"], int(r["layer"])): float(r["exact_relative_data"]) for r in layer_rows
             if r["status"] == "qualified"}
    detail, em = [], {}
    for arm in (*LEARNED, "unrolled_physics"):
        for key in CASES:
            endpoint, auxiliary = trace(key, arm)
            n = len(auxiliary) - 1
            fit0 = exact.get((key, arm, 0))
            fit = exact.get((key, arm, n))
            detail.append(dict(obs_key=key, arm=arm, exact_seed=fit0, exact_terminal=fit,
                               aux_terminal=float(auxiliary[-1]), selected_endpoint=endpoint,
                               exact_over_aux=float(fit / max(auxiliary[-1], 1e-15)) if fit is not None else None))
        real = [d for d in detail if d["arm"] == arm and d["obs_key"] in MEASURED]
        em[arm] = dict(
            exact_seed=median(d["exact_seed"] for d in real), exact_terminal=median(d["exact_terminal"] for d in real),
            aux_terminal=median(d["aux_terminal"] for d in real),
            exact_over_aux=median(d["exact_over_aux"] for d in real))
    out = HERE / "offline"
    write_rows(out / "target_amplitude.csv", table)
    write_rows(out / "auxiliary_vs_exact.csv", detail)
    dump_json(out / "mechanism_summary.json", dict(target_amplitude=summary, real_layer_alignment=em))


if __name__ == "__main__":
    main()
