"""Stage the IOP 2009 3D Fresnel files; export different views for fit and scoring."""

import argparse
from html import unescape
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import urlparse

import numpy as np


IOP = "https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data"
TARGETS = ("TwoSpheres", "TwoCubes", "Cylinder", "CubeSpheres")
POLARIZATIONS = ("PP", "TP")
FREQUENCIES = np.arange(3000, 8001, 250)
FIT = np.array([f for f in range(4000, 7251, 250) if f != 5250])
IN_BAND = np.array([5250])
OUT_BAND = np.array([7500, 7750, 8000])
FILES = [f"{target}_{pol}.exp" for target in TARGETS for pol in POLARIZATIONS]


def fetch(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    missing = [name for name in FILES if not (root / name).is_file()]
    if not missing:
        return
    page = subprocess.run(["curl", "-fsSL", "--max-time", "30", IOP],
                          capture_output=True, text=True)
    if page.returncode:
        raise RuntimeError("Could not read the publisher's supplementary data page")
    links = {}
    for value in re.findall(r'href="([^"]+)"', page.stdout):
        url = unescape(value)
        parsed = urlparse(url)
        name = PurePosixPath(parsed.path).name
        if parsed.scheme == "https" and name in missing:
            links[name] = url
    for name in missing:
        if name not in links:
            raise RuntimeError(f"Publisher did not list {name}")
        pending = root / (name + ".part")
        result = subprocess.run(["curl", "-fsSL", "--max-time", "90", "--output",
                                 str(pending), links[name]], capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Publisher download failed for {name} (curl {result.returncode})")
        pending.replace(root / name)


def ingest(source, pol):
    rows = np.loadtxt(source, ndmin=2)
    if rows.shape[1] != 10 or np.any(~np.isfinite(rows)):
        raise ValueError(f"{source.name} must have ten finite numeric columns")
    geometry = rows[:, [3, 0, 1, 2]].copy()
    geometry[:, 0] *= 1000
    snapped = np.rint(geometry).astype(np.int64)
    if np.max(abs(geometry - snapped)) > 1e-5:
        raise ValueError(f"{source.name} angles or GHz units do not match the file contract")
    _, src_az, src_pol, rx_az = snapped.T
    if np.any((src_az < 0) | (src_az > 360) | (rx_az < 0) | (rx_az > 360)):
        raise ValueError(f"{source.name} contains an azimuth outside [0, 360]")
    snapped[:, [1, 3]] %= 360
    if not np.array_equal(np.unique(snapped[:, 0]), FREQUENCIES):
        raise ValueError(f"{source.name} frequency grid differs from 3:0.25:8 GHz")
    if not np.all(np.isin(src_pol, np.arange(30, 151, 15))):
        raise ValueError(f"{source.name} polar angles do not match the catalog")
    keys = np.column_stack((snapped, np.full(len(rows), POLARIZATIONS.index(pol))))
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError(f"{source.name} contains duplicate physical channel/frequency keys")
    inc = rows[:, 4] + 1j * rows[:, 5]
    total = rows[:, 6] + 1j * rows[:, 7]
    iop_scatter = rows[:, 8] + 1j * rows[:, 9]
    # Section 5 reserves exact processed PP zeros as saturation sentinels.
    flag = (iop_scatter == 0) if pol == "PP" else np.zeros(len(rows), dtype=bool)
    return keys, inc, total, iop_scatter, flag


def split(keys, flag):
    freq, _, _, _, is_tp = keys.T
    rows = np.full(len(keys), "unused", dtype="U14")
    rows[np.isin(freq, FIT) & (is_tp == 0)] = "fit"
    rows[np.isin(freq, FIT) & (is_tp == 1)] = "cross_only"
    for group, subset in (("in", IN_BAND), ("out", OUT_BAND)):
        rows[np.isin(freq, subset) & (is_tp == 0)] = group + "_pp"
        rows[np.isin(freq, subset) & (is_tp == 1)] = group + "_tp"
    rows[flag] = "saturated"
    return rows


def study(raw, online, vault, observation):
    if online is not None:
        if online.resolve().is_relative_to(vault.resolve()) or vault.resolve().is_relative_to(online.resolve()):
            raise ValueError("Online and scorer directories must be independent")
        if raw.resolve().is_relative_to(online.resolve()):
            raise ValueError("The raw archive cannot be inside the online directory")
        for directory in (online, vault):
            directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"source": IOP, "columns": ["f_MHz", "src_az_deg", "src_polar_deg", "rx_az_deg", "pol_0PP_1TP"],
              "files": {}, "online_observation": observation if online else None}

    for ordinal, target in enumerate(TARGETS):
        test_id = f"target-{ordinal:02d}"
        parts = []
        for pol in POLARIZATIONS:
            name = f"{target}_{pol}.exp"
            keys, incident, total, iop, flag = ingest(raw / name, pol)
            group = split(keys, flag)
            counts = dict(zip(*np.unique(group, return_counts=True), strict=True))
            info = {
                "rows": len(keys), "tx": len(np.unique(keys[:, 1:3], axis=0)),
                "rx": len(np.unique(keys[:, 3])),
                "tx_az_deg": np.unique(keys[:, 1]).tolist(),
                "tx_polar_deg": np.unique(keys[:, 2]).tolist(),
                "rx_az_deg": np.unique(keys[:, 3]).tolist(),
                "row_counts": {str(key): int(count) for key, count in sorted(counts.items())},
            }
            if pol == "PP":
                eq = keys[(keys[:, 2] == 90) & ~flag]
                directions = set(map(tuple, eq[:, [0, 1, 3]]))
                info["equatorial_reciprocal_pairs_by_MHz"] = {
                    str(f): sum(1 for freq, a, b in directions if freq == f and a < b
                                and (freq, b, a) in directions)
                    for f in FREQUENCIES
                }
            report["files"][name] = info
            if online is not None:
                if ordinal == 0:
                    np.savez(vault / f"standard_{pol}.npz", keys=keys, incident=incident,
                             total=total, iop_scatter=iop, saturation=flag)
                else:
                    parts.append((keys, total - incident, iop, group))
        if online is None or ordinal == 0:
            continue
        keys, raw_scatter, iop, groups = [np.concatenate(columns) for columns in zip(*parts, strict=True)]
        fit = groups == "fit"
        held = ~(fit | (groups == "unused") | (groups == "saturated"))
        yfit = raw_scatter[fit] if observation == "raw_difference" else iop[fit]
        np.savez(online / f"{test_id}_fit.npz", keys=keys[fit], waveform=yfit)
        # Send the full prediction design, independent of saturation in held target measurements.
        is_held_geometry = np.isin(keys[:, 0], np.r_[IN_BAND, OUT_BAND]) | (
            np.isin(keys[:, 0], FIT) & (keys[:, 4] == 1))
        np.savez(online / f"{test_id}_predict_keys.npz", keys=keys[is_held_geometry])
        np.savez(vault / f"{test_id}_held.npz", keys=keys[held], raw_difference=raw_scatter[held],
                 iop_scatter=iop[held], group=groups[held])
    if online is not None:
        (online / "fit_observation.txt").write_text(observation + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--online", type=Path)
    parser.add_argument("--vault", type=Path)
    parser.add_argument("--observation", choices=("raw_difference", "iop_processed"))
    args = parser.parse_args()
    if any((args.online, args.vault, args.observation)) and not all((args.online, args.vault, args.observation)):
        parser.error("Export requires --online, --vault, and --observation")
    if args.fetch:
        fetch(args.raw)
    result = study(args.raw, args.online, args.vault, args.observation)
    args.audit.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
