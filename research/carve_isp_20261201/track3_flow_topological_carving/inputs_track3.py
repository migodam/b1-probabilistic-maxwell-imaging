"""Whitelisted online entry points for the Track 3 observations."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from math import pi
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[1]
CAMPAIGN = ARTIFACTS / "hc_cie_tap_campaign_20261130"
PART1 = ARTIFACTS / "va_cie_tap_20261201/part1_current_space"
PART2 = ARTIFACTS / "va_cie_tap_20261201/part2_large_scale_engine"
TRACK_A = ARTIFACTS / "hc_cie_large_scale_20261130/track_A"
PUBLIC_ROOT = HERE / "inputs/public"
for directory in (TRACK_A, CAMPAIGN):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import campaign_inputs as tap
from large_data import angles, coords, make_kernel, port_model

PART1_IDS = tuple(f"va1_hold_{i:03}__full10" for i in (5, 6, 15, 16))
STAGE1_IDS = (*PART1_IDS, tap.AUSTRIA_IDS[3], tap.AUSTRIA_IDS[4],
              "r13_fresh_0021", "part2_main_0000__6l")
FRESNEL_IDS = tap.FRESNEL_2001_IDS + tap.FRESNEL_2005_BALANCED_IDS
LARGE_IDS = tuple(
    f"part2_main_{i:04d}__{scale}l"
    for scale, indices in ((6, (0, 1, 3, 6, *range(12, 20))),
                           (8, (5, 8, 10, *range(20, 28), 31)))
    for i in indices
)
FRESH_IDS = tuple(f"carve3_new_{i:03d}" for i in range(20))
SMOKE_ID = "carve3_smoke"
PUBLIC_METADATA = frozenset({
    "array", "source_wave", "aperture", "noise_relative", "noise_rms", "sigma", "noise_sigma",
    "frequency", "frequency_Hz", "electrical", "receiver_radius_roi", "source_radius_m",
    "receiver_radius_m",
})
SCHEDULES = {
    6: {"dense": (1, 2, 4, 6), "sparse": (1, 3, 6)},
    8: {"dense": (1, 2, 4, 6, 8), "sparse": (1, 3, 8)},
}


@dataclass(frozen=True)
class InputContext:
    """Paths to the portable training directories only."""

    tap_stage1: Path = PUBLIC_ROOT / "tap_stage1"
    tap_supplement: Path = PUBLIC_ROOT / "tap_supplement"
    part1_online: Path = PUBLIC_ROOT / "part1"
    large_online: Path = PUBLIC_ROOT / "large"
    fresh_online: Path = HERE / "inputs/fresh20/online"
    mode: str | tuple[int, ...] = "single"
    side: int | None = None


def stage1_ids():
    return STAGE1_IDS


def stage2_ids(*, include_fresh=False):
    """Return the IDs even when a source is unavailable, preserving denominators."""
    return (*tap.PAIRED_APERTURE_IDS, *tap.AUSTRIA_IDS, *FRESNEL_IDS, *LARGE_IDS,
            *(FRESH_IDS if include_fresh else ()))


def _validate_case(case):
    if case.Y.shape != case.mask.shape or case.Y.shape != (case.nr, case.ns):
        raise ValueError(f"{case.id}: incompatible observation axes")
    if case.mask.dtype != np.dtype(bool) or not np.any(case.mask) or np.any(case.Y[~case.mask]):
        raise ValueError(f"{case.id}: invalid acquisition mask")
    if not np.isfinite(case.Y).all():
        raise ValueError(f"{case.id}: non-finite training measurement")
    return case


def _matched_case(key, bundle):
    case = tap.load_case(key, bundle=bundle)
    if case.metadata.keys() - PUBLIC_METADATA:
        raise ValueError(f"{key}: portable manifest contains a field outside the public contract")
    return _validate_case(case)


def large_scale(key):
    if key not in LARGE_IDS:
        raise KeyError(f"Unregistered large observation {key}")
    return int(key.rsplit("__", 1)[1][:-1])


def large_side(scale, side):
    side = (96 if scale == 6 else 128) if side is None else int(side)
    if side not in ((64, 96, 128) if scale == 6 else (128,)):
        raise ValueError(f"Unsupported {scale}λ inverse grid {side}")
    return side


def large_frequency_order(scale, mode):
    schedules = SCHEDULES[scale]
    supported = tuple(sorted(set(schedules["dense"]) | set(schedules["sparse"])))
    if mode == "single":
        return (scale,)
    if mode == "all":
        return supported
    if isinstance(mode, str):
        if mode in schedules:
            return schedules[mode]
        raise ValueError(f"Unknown band mode {mode}")
    requested = tuple(mode)
    if (not requested or tuple(sorted(set(requested))) != requested
            or requested[-1] != scale or any(band not in supported for band in requested)):
        raise ValueError(f"Band schedule must be increasing and terminate at {scale}λ")
    return requested


@lru_cache(maxsize=8)
def large_grid(side):
    centers = coords(side)
    mask = np.sum(centers**2, axis=1) <= .5**2
    centers.setflags(write=False)
    mask.setflags(write=False)
    return centers, 1. / (side * np.sqrt(pi)), mask


def _load_large(key, directory, mode, side):
    scale = large_scale(key)
    side = large_side(scale, side)
    requested = large_frequency_order(scale, mode)
    centers, radius, roi_mask = large_grid(side)
    supported = large_frequency_order(scale, "all")
    allowed = {"metadata"} | {
        f"f{band}_{field}" for band in supported for field in ("Y", "mask", "tx_index", "rx_index")
    }
    results = []
    with np.load(Path(directory) / f"{key}.npz", allow_pickle=False) as raw:
        if set(raw.files) != allowed:
            raise ValueError(f"{key}: unexpected fields in portable Part 2 observation")
        public = json.loads(raw["metadata"].item())
        if (public["id"] != key or public["scale"] != scale
                or public["domain_size"] != 1. or public["receiver_radius"] != 1.8
                or public["roi_radius"] != .5 or public["angular_master_count"] != 1152):
            raise ValueError(f"{key}: unexpected Part 2 acquisition contract")
        sigma = {item["electrical"]: item["noise_sigma"] for item in public["bands"]}
        for band in requested:
            stamp = f"f{band}_"
            tx, rx, y, mask = (raw[stamp + field] for field in ("tx_index", "rx_index", "Y", "mask"))
            B, S = port_model(side, band, angles(tx), angles(rx))
            # Part 2 stores a complex RMS scale. For circular Gaussian noise the
            # squared norm divided by sigma^2 has half-chi-square degrees.
            delta = sigma[band] * np.sqrt(chi2.ppf(.99, 2 * int(mask.sum())) / 2)
            case = tap._make_case(
                key, key, "part2", "large_historical",
                B, S, y, centers, (side, side), radius, 2 * pi * band,
                kernel=make_kernel(side, band), mask=mask, source_ids=tx, receiver_ids=rx,
                lower=0., upper=20., delta=delta,
                metadata={"public_roi_mask": roi_mask, "electrical": float(band),
                          "noise_sigma": float(sigma[band]), "noise_radius": "CN99_nominal",
                          "diagnostic_grid": side == 64},
            )
            results.append(_validate_case(case))
    return tuple(results)


def load_online(key, context=None, *, mode=None, side=None):
    """Return physical Cases from low frequency to terminal frequency.

    Single-band historical observations preserve the stored inverse grid. Large
    observations can use their frozen 6λ/8λ schedules and a labeled 6λ 64² replay.
    """
    context = InputContext() if context is None else context
    mode = context.mode if mode is None else mode
    side = context.side if side is None else side
    if key in LARGE_IDS:
        return _load_large(key, context.large_online, mode, side)
    if mode != "single":
        raise ValueError(f"{key}: only its archived single frequency is supported")
    if key in PART1_IDS:
        bundle = context.part1_online
    elif key in tap.AUSTRIA_IDS or key == "r13_fresh_0021":
        bundle = context.tap_stage1
    elif key in tap.PAIRED_APERTURE_IDS or key in FRESNEL_IDS:
        bundle = context.tap_supplement
    elif key in FRESH_IDS or key == SMOKE_ID:
        bundle = context.fresh_online
    else:
        raise KeyError(f"Unknown Track 3 observation {key}")
    case = _matched_case(key, bundle)
    if side is not None and tuple(case.shape) != (side, side):
        raise ValueError(f"{key}: the recorded inverse grid is {case.shape}")
    return (case,)


def public_inventory(keys, context=None):
    """Inspect every requested online observation and retain acquisition failures."""
    rows = []
    for key in keys:
        try:
            banks = load_online(key, context)
            rows.append({
                "key": key, "status": "ready",
                "bands": [
                    {"grid": list(case.shape), "electrical": case.k0 * case.roi_L / (2 * pi),
                     "tx": case.ns, "rx_rows": case.nr, "complex_channels": int(case.mask.sum())}
                    for case in banks
                ],
            })
        except (FileNotFoundError, KeyError, ValueError) as error:
            rows.append({"key": key, "status": "unavailable", "reason": str(error)})
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("queue", choices=("stage1", "stage2", "fresh20"))
    cli.add_argument("--mode", default="single")
    cli.add_argument("--side", type=int)
    cli.add_argument("--fresh-online", type=Path, default=InputContext().fresh_online)
    args = cli.parse_args()
    keys = {"stage1": stage1_ids(), "stage2": stage2_ids(), "fresh20": FRESH_IDS}[args.queue]
    context = InputContext(fresh_online=args.fresh_online, mode=args.mode, side=args.side)
    print(json.dumps(public_inventory(keys, context), indent=2))
