"""Gate-1 frozen training geometry, eligibility and empty-port calibration."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ART = ROOT / ".artifacts"
LEGACY = ART / "operator_fixedpoint_isp_20261202/gate1"
PART2 = ART / "va_cie_tap_20261201/part2_large_scale_engine"
TAP = ART / "part2_tap_ready_20261202"
PART2_IDS = [f"part2_main_{i:04d}__6l" for i in range(12,16)]
LEGACY_LEDGERS = (
    "upper.json", "upper_regional.json", "upper_austria.json",
    "upper_fresnel_single.json", "upper_fresnel_low.json",
)

sys.path.insert(0, str(LEGACY))
from prepare import load


def cases():
    registered = json.loads((LEGACY / "data/manifest.json").read_text())["cases"]
    bounds = {}
    for name in LEGACY_LEDGERS:
        for row in json.loads((LEGACY / name).read_text())["rows"]:
            bounds[row["case"], row["band"]] = (bool(row["qualified"]), name)
    selected = []
    for case in registered:
        ident = case["id"]
        if case["group"] == "multiring" or (
            case["group"] == "fresnel"
            and not ("2001_" in ident or "joint_2_4" in ident or
                     any(tag in ident for tag in ("FoamDielIntTM_6GHz", "FoamDielExtTM_8GHz")))
        ):
            continue
        evidence = [bounds[ident, band] for band in case["bands"]]
        selected.append(case | {"source": "legacy", "qualification":
                        "qualified" if all(ok for ok, _ in evidence) else "diagnostic",
                        "evidence": [src for _, src in evidence]})
    for ident in PART2_IDS:
        selected.append(dict(id=ident, group="multiring", cluster=ident,
                             bands=["2", "6"], wall_cap_s=75.0, source="tap",
                             qualification="awaiting_upper", evidence=[]))
    return selected


def measured_id(case):
    ident = case["id"].split("__")[0].split("_")
    year = ident[1]
    specimen = "_".join(ident[2:-1] if ident[-1].endswith("GHz") else ident[2:])
    if year == "2001":
        folder, nt, nr, rt, rr = "2001_iop_17_6_301",36,72,.72,.76
    else:
        folder, nt, nr, rt, rr = "2005_iop_21_6_S09",18 if "Twin" in specimen else 8,360,1.67,1.67
    return ROOT / "research/delegated/a2_literature/data" / folder / f"{specimen}.exp", nt, nr, rt, rr


def directions(turns):
    angle = 2 * np.pi * turns
    return np.column_stack((np.cos(angle), np.sin(angle)))


def legacy_dimensions(case):
    ident = case["id"]
    if ident.startswith("tm01__"):
        return 80, 80
    if case["cluster"] == "Austria":
        return 20, 40
    if case["group"] == "weak":
        return 16, 32
    _, nt, nr, _, _ = measured_id(case)
    return nt, nr


def cache_path(case, band):
    return HERE / "calibration" / f"{case['id']}--{band}.npz"


def plane_reference(arrays, sign):
    k = float(arrays["k0"])
    directions = arrays["tx_geometry"]
    predicted = np.exp(sign * 1j * k * (arrays["centers"] @ directions.T))
    gain = np.mean(predicted.conj() * arrays["B"], axis=0)
    defect = float(np.linalg.norm(predicted * gain - arrays["B"]) / np.linalg.norm(arrays["B"]))
    if defect > 1e-10:
        raise ValueError(f"Registered plane-wave convention does not reproduce incident matrix ({defect:g})")
    receiver = np.exp(sign * 1j * k * (arrays["rx_geometry"] @ directions.T)) * gain
    return receiver, defect


def restore_measured_reference(case, band, arrays):
    """Offline check only. Export empty fields strictly at the online scattering mask."""
    restore = ART / "va_cie_tap_20261201/part1_current_space/fresnel_restore"
    sys.path.insert(0, str(restore))
    from r8_acquisition import load_file, incident_fit
    path, nt, nr, rt, rr = measured_id(case)
    _, raw_scatter, raw_empty = load_file(path, float(band))
    raw_scatter, raw_empty = raw_scatter[:nr, :nt], raw_empty[:nr, :nt]
    tx, rx, mask = arrays["source_ids"], arrays["receiver_ids"], arrays["mask"]
    raw_select = np.ix_(rx, tx)
    raw_delta = np.linalg.norm((raw_scatter[raw_select] - arrays["Y"])[mask])
    rel = float(raw_delta / np.linalg.norm(arrays["Y"]))
    if not np.isfinite(rel) or rel > 1e-10:
        raise ValueError(f"Scattering data mismatch with measured reference: {rel:g}")
    tx_pos = rt * directions(np.arange(nt) / nt)
    rx_pos = rr * directions(np.arange(nr) / nr)
    np.testing.assert_allclose(arrays["tx_geometry"], tx_pos[tx], atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays["rx_geometry"], rx_pos[rx], atol=1e-12, rtol=0)
    rebuilt, cal, _ = incident_fit(raw_empty[:, tx], tx_pos[tx], rx_pos, arrays["centers"], float(arrays["k0"]))
    b_defect = float(np.linalg.norm(rebuilt-arrays["B"])/np.linalg.norm(arrays["B"]))
    if not np.isfinite(b_defect) or b_defect > 1e-10:
        raise ValueError(f"Empty-field incident calibration does not reproduce frozen B ({b_defect:g})")
    reference = np.where(mask, raw_empty[raw_select], 0)
    if not np.isfinite(reference).all() or np.any(reference[mask] == 0):
        raise ValueError("Missing or zero empty field on a training channel")
    output = cache_path(case, band)
    output.parent.mkdir(exist_ok=True)
    np.savez_compressed(output, reference=reference, source_ids=tx, receiver_ids=rx, mask=mask)
    return dict(raw_file=str(path.relative_to(ROOT)), relative_scattering_defect=rel,
                relative_incident_defect=b_defect, reference_min_amplitude=float(abs(reference[mask]).min()),
                empty_calibration_median_validation=float(np.median([r["validation_relative"] for r in cal])))


def legacy_band(case, band):
    arrays = load(LEGACY / "data/online" / f"{case['id']}--{band}.npz")
    return arrays


def tap_bands(case):
    """Read the 96² public split only. Historical continuation seeds are excluded."""
    sys.path.insert(0, str(PART2))
    from multiband_data import load_online, track
    selected = tuple(map(int, case["bands"]))
    archive = load(TAP / "inputs/paired/online" / (case["id"] + ".npz"))
    scan = load_online(PART2 / "dataset_multiband", case["id"], 96, frequencies=selected)
    config = json.loads((PART2 / "FROZEN_INVERSE.json").read_text())
    for original in scan.bands:
        f = original.electrical
        stamp = f"f{f}_"
        src, rx, mask, observed = (archive[stamp + name] for name in ("tx_index", "rx_index", "mask", "Y"))
        cols = np.searchsorted(original.tx_index, src)
        rows = np.searchsorted(original.rx_index, rx)
        np.testing.assert_array_equal(original.tx_index[cols], src)
        np.testing.assert_array_equal(original.rx_index[rows], rx)
        sel = np.ix_(rows, cols)
        np.testing.assert_array_equal(mask, original.mask[sel])
        np.testing.assert_array_equal(observed, original.Y[sel])
        arrays = dict(B=original.B[:, cols], S=original.S[rows], Y=observed, mask=mask,
                      centers=scan.centers, shape=np.array((96,96)), k0=original.k,
                      radius=scan.radius, kernel0=track.make_kernel(96,f), lower=0.,
                      upper=float(config["settings"]["upper"]), roi_mask=scan.roi_mask.ravel(),
                      source_ids=src, receiver_ids=rx, tx_geometry=directions(src/1152),
                      rx_geometry=original.rx_xy[rows], measured=False, loss=0.,
                      delta=float(original.noise_sigma * np.sqrt(mask.sum())))
        yield arrays, original.tx_index, original.rx_index


def load_bands(case, *, calibration=True):
    if case["source"] == "tap":
        for arrays, all_tx, all_rx in tap_bands(case):
            reference, _ = plane_reference(arrays, +1)
            yield arrays, reference, all_tx, all_rx
        return
    nt, nr = legacy_dimensions(case)
    for band in case["bands"]:
        arrays = legacy_band(case, band)
        if arrays["measured"]:
            reference = None
            if calibration:
                empty = load(cache_path(case, band))
                for key in ("source_ids", "receiver_ids", "mask"):
                    np.testing.assert_array_equal(empty[key], arrays[key])
                reference = empty["reference"]
        else:
            reference, _ = plane_reference(arrays, +1 if case["cluster"] == "Austria" else -1)
        yield arrays, reference, np.arange(nt), np.arange(nr)
