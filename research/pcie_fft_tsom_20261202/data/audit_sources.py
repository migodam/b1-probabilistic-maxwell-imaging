"""Local provenance audit for P-CIE source arrays and sealed scorer interfaces."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from pcie_data import (
    FRESNEL_RESTORED, PART1, PART2, ROOT, SRAP, TOP, _bundle_record, _load_bundle,
    list_cases, load_case,
)
from data.pcie_data_truth import load_score_case


HERE = Path(__file__).resolve().parent


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _check_lags(case):
    probes = np.asarray([0, 1, case.side, case.n // 2, case.n - 1])
    basis = np.zeros((case.n, len(probes)))
    basis[probes, np.arange(len(probes))] = 1.
    edges = case.G.apply(basis)
    if case.G.dense is not None:
        np.testing.assert_allclose(edges, case.G.dense[:, probes], rtol=3e-13, atol=2e-15)
    probe = case.B[:, 0]
    target = case.B[:, -1]
    left = np.vdot(target, case.G.apply(probe))
    right = np.vdot(case.G.adjoint(target), probe)
    return float(abs(left - right) / max(1., abs(left), abs(right)))


def _fresnel_raw(case, truth, cache):
    observation = case.id
    original = case.metadata["group"] == "2005_original"
    first_parts = observation.split("_")
    year = 2001 if observation.startswith("fresnel_2001") else 2005
    if year == 2001:
        name = observation.split("_2GHz")[0].removeprefix("fresnel_2001_")
    else:
        name = first_parts[0 if original else 2]
    frequency = case.metadata["frequency_Hz"] / 1e9
    if (name, frequency) not in cache:
        family = "2001_iop_17_6_301" if year == 2001 else "2005_iop_21_6_S09"
        raw = ROOT / "research/delegated/a2_literature/data" / family / f"{name}.exp"
        rows = np.loadtxt(raw)
        rows = rows[np.isclose(rows[:, 2], frequency)]
        tx, rx = rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1
        values = np.conj((rows[:, 3] + 1j * rows[:, 4]) - (rows[:, 5] + 1j * rows[:, 6]))
        nr, nt = (72, 36) if year == 2001 else (360, 18)
        full = np.full((nr, nt), np.nan + 1j * np.nan)
        full[rx, tx] = values
        assert np.isfinite(full).sum() == len(rows)
        cache[name, frequency] = full, str(raw.relative_to(ROOT))
    full, path = cache[name, frequency]
    for split in (case, *truth.holdouts.values()):
        y = full[np.ix_(split.receiver_ids, split.source_ids)]
        assert np.array_equal(y[split.M], split.Y[split.M]), observation

    restored = _bundle_record(FRESNEL_RESTORED, observation, case.queue, case.object_id)
    S, B, Y, M, centers, kernel, k, radius, *_ = _load_bundle(restored)
    for a, b in zip((S, B, Y, M, centers, kernel, k, radius),
                    (case.S, case.B, case.Y, case.M, case.centers, case.G.kernel, case.k, case.radius),
                    strict=True):
        assert np.array_equal(a, b), observation
    return path


def _fixed_synthetic(case):
    if case.queue in {"r13", "r14"}:
        native = load_case(case.id, native_legacy=True)
        fields = ("Y", "M", "source_ids", "receiver_ids", "k", "roi_L", "bounds", "delta")
        for field in fields:
            np.testing.assert_allclose(getattr(case, field), getattr(native, field), rtol=3e-14)
        for field in ("Y", "M", "source_ids", "receiver_ids"):
            assert np.array_equal(getattr(case, field), getattr(native, field)), (case.id, field)
        assert native.side == 24 and case.side != case.metadata["forward_side"]
        _check_lags(native)
        return
    if case.queue not in {"austria", "srap"}:
        return
    path = (TOP if case.queue == "austria" else SRAP) / "public" / f"{case.id}.npz"
    with np.load(path, allow_pickle=False) as obs:
        for key, value in (("Y", case.Y), ("S", case.S), ("E", case.B)):
            assert np.array_equal(obs[key], value), (case.id, key)


def _part2():
    base = PART2 / "dataset_multiband"
    prefix_root = PART2 / "results/inverse_r07/shared_1lambda/prefix"
    rows = []
    seen = Counter()
    warm_times = []
    frozen = json.loads((PART2 / "FROZEN_INVERSE.json").read_text())
    for path in sorted((base / "online").glob("part2_main_*.npz")):
        observation = path.stem
        receipt_path = prefix_root / f"{observation}.json"
        warm_path = prefix_root / f"{observation}.npz"
        offline = base / "offline" / path.name
        assert offline.is_file()
        receipt = json.loads(receipt_path.read_text())
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            y1 = archive["f1_Y"]
            mask1 = archive["f1_mask"]
            assert y1.shape == mask1.shape == (16, 12) and mask1.all()
            high = meta["scale"]
        assert meta["id"] == receipt["observation"] == observation
        assert receipt["device"] == "cuda" and receipt["side"] == 24
        assert receipt["settings"] == dict(frozen["settings"], backend="cudss")
        index = receipt["selected_index"]
        selected, = [a for a in receipt["events"] if a.get("array_index") == index]
        assert selected["qualified"] and selected["selected_in_time"]
        with np.load(warm_path, allow_pickle=False) as warm:
            assert warm["original_current"].shape == (24 * 24, 12)
            assert np.array_equal(warm["material"], warm["candidate_materials"][index])
            assert np.array_equal(warm["prediction"], warm["candidate_prediction"][index])
            assert np.isclose(np.linalg.norm((warm["prediction"] - y1)[mask1]) /
                              np.linalg.norm(y1[mask1]), selected["train_residual"], rtol=1e-12)
        seen[high] += 1
        warm_times.append(receipt["wall_seconds"])
        rows.append(dict(observation_id=observation, terminal_electrical_side=high,
                         coarse_sides=meta["coarse_sides"], source_frequencies=meta["schedules"],
                         training_archive=str(path.relative_to(ROOT)),
                         offline_reference=str(offline.relative_to(ROOT)),
                         warm_archive=str(warm_path.relative_to(ROOT)),
                         warm_receipt=str(receipt_path.relative_to(ROOT)),
                         warm_side=receipt["side"], warm_wall_s=receipt["wall_seconds"],
                         exposure="Track A previously scored" if high == 6 and observation.split("__")[0].endswith(
                             ("0000", "0001", "0003", "0006")) or high == 8 and observation.split("__")[0].endswith(
                             ("0005", "0008", "0010")) else "new in Part 2, scored there"))
    assert seen == {6: 12, 8: 12}
    write_json("PART2_SOURCES.json", dict(
        independent_materials_by_terminal=seen, view_wall_s=frozen["seconds_by_view"],
        warm_wall_s=[min(warm_times), max(warm_times)], rows=rows))


def main():
    rows, checks, raw = [], [], {}
    numerical_gaps = []
    for row in list_cases():
        case = load_case(row["case_id"])
        truth = load_score_case(case.id)
        _fixed_synthetic(case)
        numerical_gaps.append(_check_lags(case))
        rows.append(dict(row, dx=case.dx, k=case.k, kL=case.kL, delta=case.delta,
                         source_ids=case.source_ids.tolist(), receiver_ids=case.receiver_ids.tolist(),
                         per_source_train_channels=case.M.sum(axis=0).tolist()))
        receipt = dict(case_id=case.id, reference=str(Path(truth.source).relative_to(ROOT)),
                       holdout_channels={name: int(split.M.sum()) for name, split in truth.holdouts.items()})
        if case.measured:
            receipt["raw_measurement"] = _fresnel_raw(case, truth, raw)
        checks.append(receipt)
    counts = Counter(row["queue"] for row in rows)
    assert counts == dict(austria=6, p1=60, r13=48, r14=24, srap=48, fresnel=22)
    write_json("TRAINING_MANIFEST.json", dict(observations=len(rows), queue_counts=counts, rows=rows))
    write_json("OFFLINE_AUDIT.json", dict(observations=len(rows), worst_fft_adjoint_relative_gap=max(numerical_gaps),
                                        raw_fresnel_file_bands=len(raw), rows=checks))
    _part2()
    print(counts)


if __name__ == "__main__":
    main()
