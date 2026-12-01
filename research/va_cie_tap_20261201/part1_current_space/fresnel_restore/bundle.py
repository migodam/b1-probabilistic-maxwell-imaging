"""Portable preparation for the exact TOP and Track 4 Fresnel observations."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from part1_io import OBSERVATION_FIELDS, read_json, save_npz, write_json  # Sets the portable archive path.
import campaign_inputs as archive

from .r8_acquisition import incident_fit, load_file, operators
from .track4_masks import directions, edge_keys, layout_masks


C0 = 299792458.0
OFFLINE_SCHEMA = "va_part1_fresnel_offline_v1"
OBJECTS = (
    ("2001", "dielTM_dec8f", (2,), 36),
    ("2001", "twodielTM_8f", (2,), 36),
    ("2005", "FoamTwinDielTM", (6, 8), 18),
    ("2005", "FoamDielIntTM", (6, 8), 8),
    ("2005", "FoamDielExtTM", (6, 8), 8),
)
FRESNEL_IDS = (
    archive.FRESNEL_2005_IDS
    + archive.FRESNEL_2001_IDS
    + archive.FRESNEL_2005_BALANCED_IDS
)


def _grid(side, width):
    spacing = width / side
    axis = (np.arange(side) + 0.5) * spacing - width / 2.0
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return np.c_[xx.ravel(), yy.ravel()]


def _case(key, base, cohort, B, op, y, mask, sources, centers, side, meta, delta=None):
    return archive._make_case(
        key,
        base,
        cohort,
        cohort,
        B,
        op["S"],
        np.where(mask, y, 0.0),
        centers,
        (side, side),
        op["radius"],
        op["k"],
        mask=mask,
        source_ids=sources,
        delta=delta,
        metadata=meta,
        measured=True,
    )


def _holdout(B, y, mask):
    sources = np.flatnonzero(mask.any(axis=0))
    return dict(
        B=B[:, sources],
        Y=np.where(mask[:, sources], y[:, sources], 0.0),
        mask=mask[:, sources],
        source_ids=sources,
    )


def _top_views(name, frequency, y, empty):
    """The measured branch of TOP run_killtest.py::prepare_one."""
    keys = [f"{name}_{frequency}GHz_{count}tx" for count in (13, 6)]
    keys = [key for key in keys if key in archive.FRESNEL_2005_IDS]
    if not keys:
        return
    ids = np.flatnonzero(np.isfinite(y).any(axis=0))
    y, empty = y[:, ids], empty[:, ids]
    ns, nr = len(ids), len(y)
    tx_angles = ids * 2 * np.pi / ns
    rx_angles = np.arange(nr) * 2 * np.pi / nr
    sources = 1.67 * np.c_[np.cos(tx_angles), np.sin(tx_angles)]
    receivers = 1.67 * np.c_[np.cos(rx_angles), np.sin(rx_angles)]
    side, width = 60, 0.2
    centers = _grid(side, width)
    hz = frequency * 1e9
    k = 2 * np.pi * hz / C0
    op = operators(centers, sources, receivers, width / side, k, dense=False)
    B, calibration, _ = incident_fit(empty, sources, receivers, centers, k)
    all_sources = np.arange(ns)
    for key in keys:
        if ns == 18 and key.endswith("_13tx"):
            held = np.array([0, 4, 8, 12, 16])
            train = np.setdiff1d(all_sources, held)
        elif ns == 18:
            train = np.array([0, 3, 6, 9, 12, 15])
            held = np.setdiff1d(all_sources, train)
        else:
            held = np.array([0, 4])
            train = np.setdiff1d(all_sources, held)
        mask = np.isfinite(y)
        compact = np.stack([y[mask[:, source], source] for source in train], axis=1)
        meta = dict(
            aperture="measured_source_specific",
            frequency_Hz=hz,
            fine=0,
            noise_relative=None,
            noise_seed=None,
            material_id=name.removesuffix("TM"),
            observation_path=f"research/top_venue_killtest_20261120/.runs/public/{key}.npz",
            provenance="original_measured_training_archive",
            noise_ball_relative=0.15,
            calibration_median_validation=float(
                np.median([row["validation_relative"] for row in calibration])
            ),
        )
        case = _case(
            key,
            key,
            "fresnel_2005",
            B[:, train],
            op,
            y[:, train],
            mask[:, train],
            train,
            centers,
            side,
            meta,
            delta=0.15 * np.linalg.norm(compact),
        )
        yield (
            case,
            {
                "source": dict(
                    B=B[:, held],
                    Y=np.where(mask[:, held], y[:, held], 0.0),
                    mask=mask[:, held],
                    source_ids=held,
                )
            },
        )


def _track4_views(year, name, frequency, expected_ns, y, empty):
    """The standard multipole calibration and split used by Track 4 prepare.py."""
    ids = np.flatnonzero(np.isfinite(y).any(axis=0))
    if not np.array_equal(ids, np.arange(expected_ns)):
        raise ValueError(
            f"{name} {frequency} GHz does not have the archived transmitting sources"
        )
    y, empty = y[:, ids], empty[:, ids]
    ns, nr = len(ids), len(y)
    td, rd = 360 * np.arange(ns) / ns, 360 * np.arange(nr) / nr
    relative = (rd[:, None] - td) % 360
    observed = np.isfinite(y)
    if not np.array_equal(observed, (relative >= 60.0) & (relative <= 300.0)):
        raise ValueError(
            f"{name} {frequency} GHz differs from the archived receiver coverage"
        )
    foam = year == "2005"
    layouts, holds, _, _ = layout_masks(observed, edge_keys(td, rd, foam), rd)
    rt, rr = (1.67, 1.67) if foam else (0.72, 0.76)
    side, width = (60, 0.2) if foam else (24, 0.16)
    centers = _grid(side, width)
    k = 2 * np.pi * frequency * 1e9 / C0
    sources, receivers = rt * directions(td), rr * directions(rd)
    op = operators(centers, sources, receivers, width / side, k, dense=False)
    B, _, _ = incident_fit(empty, sources, receivers, centers, k)
    base = f"fresnel_{year}_{name}_{frequency}GHz"
    cohort = "fresnel_2005_balanced" if foam else "fresnel_2001"
    holdout = {name: _holdout(B, y, mask) for name, mask in holds.items()}
    for layout, mask in layouts.items():
        key = f"{base}__{layout}"
        tx = np.flatnonzero(mask.any(axis=0))
        meta = dict(
            material_id=name.removesuffix("TM"),
            layout=layout,
            frequency_Hz=frequency * 1e9,
            noise_relative=None,
            source_radius_m=rt,
            receiver_radius_m=rr,
            observation_path=(
                ".artifacts/hc_cie_parallel_20261129/track4_array_wavefront/"
                f"fresnel/public_local/{key}.npz"
            ),
            provenance="original_measured_training_archive",
        )
        yield (
            _case(
                key,
                base,
                cohort,
                B[:, tx],
                op,
                y[:, tx],
                mask[:, tx],
                tx,
                centers,
                side,
                meta,
            ),
            holdout,
        )


def _prepared(raw_dirs):
    for year, name, frequencies, count in OBJECTS:
        path = raw_dirs[year] / f"{name}.exp"
        for frequency in frequencies:
            _, y, empty = load_file(path, frequency)
            yield from _track4_views(year, name, frequency, count, y, empty)
            if year == "2005":
                yield from _top_views(name, frequency, y, empty)


def _public(case, bundle, operators_rows):
    op = dict(
        S=case.S,
        centers=case.centers,
        kernel0=case._kernel0,
        shape=np.asarray(case.shape),
        k0=np.asarray(case.k0),
        radius=np.asarray(case.radius),
    )
    operator_id = archive._operator_id(op)
    path = bundle / "operators" / f"{operator_id}.npz"
    if operator_id not in operators_rows or not path.is_file():
        save_npz(path, **op)
        operators_rows[operator_id] = dict(
            bytes=path.stat().st_size, blake2b=archive._blake2(path)
        )
    path = bundle / "observations" / f"{case.id}.npz"
    fields = {field: getattr(case, field) for field in OBSERVATION_FIELDS}
    if path.is_file():
        with np.load(path, allow_pickle=False) as previous:
            if set(previous.files) != set(fields) or any(
                not np.array_equal(previous[name], value)
                for name, value in fields.items()
            ):
                raise FileExistsError(
                    f"Existing Fresnel training arrays differ for {case.id}. Use a clean bundle."
                )
    else:
        save_npz(path, **fields)
    return dict(
        case_id=case.case_id,
        cohort=case.cohort,
        suite=case.suite,
        operator_id=operator_id,
        lower=case.lower,
        upper=case.upper,
        delta=case.delta,
        measured=True,
        shape=case.shape,
        tx=case.ns,
        rx=case.nr,
        channels=int(case.mask.sum()),
        metadata=case.metadata,
        bytes=path.stat().st_size,
        blake2b=archive._blake2(path),
    )


def restore(raw_2001, raw_2005, bundle, offline):
    """Merge all training rows into a portable bundle and write local-only holdouts."""
    started, cpu = perf_counter(), process_time()
    bundle, offline = Path(bundle).resolve(), Path(offline).resolve()
    if (
        offline == bundle
        or offline.is_relative_to(bundle)
        or bundle.is_relative_to(offline)
    ):
        raise ValueError(
            "Give training and offline scoring archives separate directories"
        )
    raw_dirs = {"2001": Path(raw_2001), "2005": Path(raw_2005)}
    for year, name, _, _ in OBJECTS:
        source = raw_dirs[year] / f"{name}.exp"
        if not source.is_file():
            raise FileNotFoundError(
                f"Official Fresnel measurement file is missing: {source}"
            )
    manifest_path = bundle / "manifest.json"
    manifest = (
        read_json(manifest_path)
        if manifest_path.is_file()
        else dict(schema=archive.SCHEMA, ids=[], observations={}, operators={})
    )
    if manifest["schema"] != archive.SCHEMA:
        raise ValueError("Existing bundle uses a different observation schema")

    observations, files, written = {}, {}, set()
    for case, holds in _prepared(raw_dirs):
        observations[case.id] = _public(case, bundle, manifest["operators"])
        files[case.id] = {}
        for split, data in holds.items():
            name = f"{case.case_id}__{split}.npz"
            if name not in written:
                save_npz(
                    offline / "splits" / name, **data, receiver_ids=case.receiver_ids
                )
                written.add(name)
            files[case.id][split] = name

    if set(observations) != set(FRESNEL_IDS):
        raise RuntimeError(
            "Restored observation IDs differ from the frozen Fresnel roster"
        )
    manifest["observations"].update(observations)
    manifest["ids"] = list(dict.fromkeys([*manifest["ids"], *FRESNEL_IDS]))
    used = {row["operator_id"] for row in manifest["observations"].values()}
    manifest["operators"] = {
        key: v for key, v in manifest["operators"].items() if key in used
    }
    write_json(manifest_path, manifest)
    report = dict(
        schema=OFFLINE_SCHEMA,
        training_bundle=os.path.relpath(bundle, offline),
        files=files,
        observations=len(observations),
        holdout_splits=len(written),
        wall_s=perf_counter() - started,
        CPU_s=process_time() - cpu,
    )
    write_json(offline / "manifest.json", report)
    return report
