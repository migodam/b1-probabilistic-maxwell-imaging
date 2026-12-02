"""Offline same-fold scoring of already sealed Gate-1 endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes
from threadpoolctl import threadpool_limits

from inputs import HERE, PART2, TAP, cases, load_bands
from exact import Ports
from run_gate1 import ARMS
import score as legacy


def tap_scoring_inputs(case, name):
    """Use the same scores as TAP with all legal source pairs on each fold."""
    frequency = int(name)
    if name not in case["bands"]:
        raise ValueError(f"Undeclared band {name} for {case['id']}")
    online = next(load_bands(case | {"bands":[name]}))[0]
    from multiband_data import track
    oid = case["id"]
    split = json.loads((TAP/"inputs/paired/SPLITS.json").read_text())[oid]
    train_rx = split[name]["train_rx"]
    hold_rx = split[name]["hold_rx"]
    all_fit_rx = set().union(*(set(stage["train_rx"]) for stage in split.values()))
    all_fit_tx = set().union(*(set(stage["train_tx"]) for stage in split.values()))
    private = PART2/"dataset_multiband/offline"/(oid+".npz")
    with np.load(private, allow_pickle=False) as archive:
        stamp = f"f{frequency}_"
        src, rx, hold_tx = (archive[stamp+k] for k in ("tx_index", "rx_index", "heldout_index"))
        train, held = (archive[stamp+k] for k in ("noisy", "heldout_master_noisy"))
        material = archive["material_96"].reshape(online["shape"])
    if set(hold_rx) & all_fit_rx or set(hold_tx) & (all_fit_tx | all_fit_rx | {(i+576)%1152 for i in all_fit_rx}):
        raise ValueError("TAP heldout roles overlap its published training partition")
    np.testing.assert_array_equal(src, online["source_ids"])
    np.testing.assert_array_equal(train_rx, online["receiver_ids"])
    np.testing.assert_array_equal(train[np.isin(rx, train_rx)], online["Y"])
    fit_rx = np.isin(rx, train_rx)
    held_rx = np.isin(rx, hold_rx)
    if not (fit_rx | held_rx).all() or not held_rx.any():
        raise ValueError("Every Gate-1 terminal comparison band needs a receiver holdout")
    tx = np.r_[src, hold_tx]
    fit_src = np.arange(len(tx)) < len(src)
    mask = dict(train_mask=fit_rx[:,None] & fit_src[None,:],
                source_only=fit_rx[:,None] & ~fit_src[None,:],
                receiver_only=held_rx[:,None] & fit_src[None,:],
                double=held_rx[:,None] & ~fit_src[None,:])
    mask["joint_physical"] = mask["double"].copy()
    weak = material < .05*material.max()
    cavity = binary_fill_holes(~weak) & weak
    return online, dict(B=track.source_matrix(online["centers"],frequency,track.angles(tx)),
                        S=track.receiver_matrix(online["centers"],96,frequency,track.angles(rx)),
                        Y=np.hstack((train,held)), source_ids=tx, receiver_ids=rx,
                        material=material, interior=~weak, background=weak & ~cavity, cavity=cavity,
                        **mask)


class Band(legacy.Band):
    def __init__(self, name, case):
        if case["source"] != "tap":
            super().__init__(name, case)
            return
        self.name = name
        self.online, self.private = tap_scoring_inputs(case, name)
        self.op = Ports(self.online)
        self.train_columns = legacy.train_column_index(self.online, self.private)
        self.measurements = self.private["Y"]
        self.masks = {key: self.private[key] for key in legacy.FOLDS}
        self.joint_provenance = "tap_disjoint_source_receiver_original_noisy"
        self.vertex_phi = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--runs", type=Path, default=HERE/"runs")
    parser.add_argument("--output", type=Path, default=HERE/"scoring")
    parser.add_argument("--replay-seconds", type=float, default=90.0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    legacy.ARMS = ARMS
    legacy.LABELS = ("DBIM+TV","Soft-Visible CIE","Hard CIE","Log ratio + unwrapping","Phase-Flow")
    legacy.Band = Band
    audit = json.loads((HERE/"input_audit.json").read_text())["cases"]
    registered = [c for c in cases() if not args.case or c["id"] in args.case]
    upper = {(c["id"], band): c["qualification"] == "qualified"
             for c in registered for band in c["bands"] if c["qualification"] != "awaiting_upper"}
    metrics, coverage = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output/"figures"
    if not args.no_figures:
        figures.mkdir(exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for case in registered:
            rows, status = legacy.score_case(case, args.runs, upper, figures,
                                             args.replay_seconds, not args.no_figures)
            qualification = audit[case["id"]]["phaseflow_qualification"]
            metrics.extend(r | {"phaseflow_qualification": qualification} for r in rows)
            coverage.extend(r | {"phaseflow_qualification": qualification} for r in status)
    legacy.write_csv(args.output/"metrics.csv", metrics)
    legacy.write_csv(args.output/"coverage.csv", coverage)


if __name__ == "__main__":
    main()
