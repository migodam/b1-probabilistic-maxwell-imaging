"""Normalize existing fit-only Maxwell observations for the Dir4 runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import hankel1, jv


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / ".artifacts/base_polarization_20261202/run"
PART1 = ROOT / ".artifacts/va_cie_tap_20261201/part1_current_space"
CARVE = ROOT / ".artifacts/carve_isp_20261201/track2_cascade_carving_net/evaluation_assets"
DEFAULT_OUT = HERE / "data" / "online"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def xy_order(n, components=1):
    """Read x-major output cells from y-major input cells."""
    if components == 1:
        return np.arange(n * n).reshape(n, n).T.ravel()
    return np.arange(n * n * components).reshape(n, n, components).transpose(1, 0, 2).ravel()


def centered_kernel(kernel0, n):
    """Convert periodic y/x lag offsets into centered x/y lag offsets."""
    lag = np.arange(1 - n, n)
    return kernel0[np.ix_(lag % kernel0.shape[0], lag % kernel0.shape[1])].T.copy()


def square_grid(n, side):
    axis = (np.arange(n) + .5 - n / 2) * (side / n)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def disk_receiver(n, side, k, rx_xy):
    centers = square_grid(n, side)
    radius = side / (n * np.sqrt(np.pi))
    d = np.linalg.norm(rx_xy[:, None] - centers[None, :], axis=-1)
    return .5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * d)


def disk_ports(n, side, k, theta, rx_xy, sign):
    """Parent equal-area disk receiver with the specified plane-wave convention."""
    from em import disk_kernel

    centers = square_grid(n, side)
    directions = np.stack((np.cos(theta), np.sin(theta)))
    b = np.exp(sign * 1j * k * (centers @ directions))
    return b, disk_receiver(n, side, k, rx_xy), disk_kernel(n, k, side)


def base_operators(n, side, k, pol, theta, rx_xy, rx_pol):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.base_polarization_20261202.coarse import _tm_regular, _tm_self
    from research.base_polarization_20261202.te_operator import TEOperator

    if pol == "TE":
        op = TEOperator(n=n, side=side, k=k, quadrature="square")
        order = xy_order(n, 2)
        b = op.incident(theta).reshape(2 * n * n, len(theta))[order]
        s = op.receivers(rx_xy, rx_pol)[:, order]
        xx, xy, yy = np.moveaxis(op.kernel.transpose(1, 0, 2), -1, 0)
        kernel = np.empty(xx.shape + (2, 2), dtype=np.complex128)
        kernel[..., 0, 0], kernel[..., 0, 1] = xx, xy
        kernel[..., 1, 0], kernel[..., 1, 1] = xy, yy
        return b, s, kernel
    centers = square_grid(n, side)
    dirs = np.stack((np.cos(theta), np.sin(theta)))
    h = side / n
    lag = np.arange(1 - n, n) * h
    dx, dy = np.meshgrid(lag, lag, indexing="ij")
    keep = (dx != 0) | (dy != 0)
    kernel = np.empty(dx.shape, dtype=np.complex128)
    kernel[keep] = _tm_regular(dx[keep], dy[keep], h, k, "square")
    kernel[~keep] = _tm_self(h, k, "square")
    dx, dy = (rx_xy[:, None] - centers[None, :]).transpose(2, 0, 1)
    return (np.exp(1j * k * (centers @ dirs)),
            _tm_regular(dx, dy, h, k, "square"), kernel)


def fit_fields(y, mask, source_ids, receiver_ids):
    if y.shape != mask.shape or y.shape != (len(receiver_ids), len(source_ids)):
        raise ValueError("Receiver-by-source measurement or mask shape mismatch")
    if mask.dtype != bool or not mask.any() or not np.isfinite(y[mask]).all():
        raise ValueError("Fit mask must select finite physical measurements")
    return dict(y_train=np.where(mask, y, 0).T.copy(), train_mask=mask.T.copy(),
                source_ids=source_ids, receiver_ids=receiver_ids)


def base_observations(out, grids):
    rows = []
    for path in sorted((BASE / "obs").glob("*.npz")):
        obs = read_npz(path)
        ident, pol = str(obs["id"]), str(obs["pol"])
        unit = ident.removeprefix("bp2_20261202_").split(f"_{pol}_")[0]
        side, k = float(obs["side"]), float(obs["k"])
        noise = float(obs["relative_noise"])
        y = obs["y"]
        # Parent freezes the noise relative to the clean signal, not the noisy norm.
        actual_noise = float(read_json(BASE / "acquisition" / f"{ident}.json")["actual_noise"])
        if not np.isclose(actual_noise, noise):
            raise ValueError(f"Noise fraction mismatch for {ident}")
        for n in grids:
            key = f"{ident}__n{n}"
            b, s, kernel = base_operators(n, side, k, pol, obs["theta"], obs["rx_xy"],
                                          obs["rx_pol"])
            fields = fit_fields(y, np.ones_like(y, dtype=bool), obs["tx_train"], obs["rx_train"])
            write_npz(out / f"{key}.npz", **fields, b=b, s=s, kernel=kernel,
                      centers=square_grid(n, side), n=n, side=side, k=k, pol=pol,
                      chi_min=obs["eps_box"][0] - 1., chi_max=obs["eps_box"][1] - 1.,
                      m_init=np.zeros(n*n), noise_relative=noise, noise_absolute=np.nan,
                      theta=obs["theta"], rx_xy=obs["rx_xy"], rx_pol=obs["rx_pol"])
            rows.append(dict(id=key, parent_id=ident, unit=unit, lane="base", pol=pol,
                             n=n, source_path=str(path.relative_to(ROOT)),
                             provenance="base_polarization_tmte5_20261202; FVM 109 ppw",
                             exposure="known geometry and previously scored", fit_ports=y.size))
    if len(rows) != 10 * len(grids):
        raise ValueError(f"Expected 10 archived base observation files, got {len(rows)} grid views")
    return rows


def packed_fields(obs, op, row):
    n, n_other = op["shape"]
    if n != n_other:
        raise ValueError(f"Expected a square inverse grid, got {op['shape']}")
    n = int(n)
    order = xy_order(n)
    centers = op["centers"][order]
    side = float(np.linalg.norm(centers[n] - centers[0]) * n)
    if not np.allclose(centers, square_grid(n, side), rtol=1e-11, atol=1e-13):
        raise ValueError("Archived cell ordering or ROI differs from canonical x-major grid")
    fields = fit_fields(obs["Y"], obs["mask"], obs["source_ids"], obs["receiver_ids"])
    lo, hi = row["bounds"] if "bounds" in row else (row["lower"], row["upper"])
    delta = row.get("delta")
    return dict(**fields, b=obs["B"][order], s=op["S"][:, order],
                kernel=centered_kernel(op["kernel0"], n), centers=centers,
                n=n, side=side, k=op["k0"], pol="TM", chi_min=lo, chi_max=hi,
                m_init=obs["m_init"][order],
                noise_relative=row.get("metadata", {}).get("noise_relative", np.nan),
                noise_absolute=np.nan if delta is None else delta)


def archive_observations(out, lane, origin, manifest_name, source_family, select):
    manifest = read_json(origin / manifest_name)["observations"]
    entries = manifest.items() if isinstance(manifest, dict) else ((x["id"], x) for x in manifest)
    rows = []
    for ident, row in entries:
        if not select(ident, row):
            continue
        obs_path = origin / "observations" / f"{ident}.npz"
        op_path = origin / "operators" / f"{row.get('operator_id', row.get('operator'))}.npz"
        packed = packed_fields(read_npz(obs_path), read_npz(op_path), row)
        channel_count = int(packed["train_mask"].sum())
        if channel_count != row.get("channels", row.get("fit_ports")):
            raise ValueError(f"Fit manifest and mask disagree for {ident}")
        write_npz(out / f"{ident}.npz", **packed)
        unit = "Austria" if lane == "austria" else row.get("unit", row.get("object_id"))
        rows.append(dict(id=ident, parent_id=ident, unit=unit, lane=lane, pol="TM",
                         n=packed["n"], fit_ports=channel_count,
                         condition=row.get("condition", ident.split("__")[-1]),
                         metadata=row.get("metadata", {}),
                         reference_noise=("instrument floor unavailable" if row["measured"]
                                          else "original injected noise"),
                         source_path=str(obs_path.relative_to(ROOT)),
                         operator_path=str(op_path.relative_to(ROOT)),
                         provenance=source_family, exposure="historically evaluated"))
    return rows


def regrid_public(row, fit, n):
    """Construct the same public ports on a finer physical propagation grid."""
    from em import disk_kernel

    if n == int(fit["n"]):
        return fit
    side, k = float(fit["side"]), float(fit["k"])
    src, rx = fit["source_ids"], fit["receiver_ids"]
    centers = square_grid(n, side)
    lane = row["lane"]
    if lane == "base":
        b, s, kernel = base_operators(n, side, k, str(fit["pol"]), fit["theta"],
                                      fit["rx_xy"], fit["rx_pol"])
    elif lane in ("austria", "part1"):
        if lane == "part1":
            cfg = read_json(PART1 / "inputs/primary/completion" / f"{row['unit']}.json")["public_design"]
            rotation = np.deg2rad(cfg["rotation_deg"])
            tx_theta = rotation + 2 * np.pi / 20 * src
            rx_theta = rotation + .031 + 2 * np.pi / 40 * rx
            radius, sign = 1.75, -1
        else:
            tx_theta = 2 * np.pi / 20 * src
            rx_theta = 2 * np.pi / 40 * rx
            radius, sign = 3.75, 1
        rx_xy = radius * np.stack((np.cos(rx_theta), np.sin(rx_theta)), axis=-1)
        b, s, kernel = disk_ports(n, side, k, tx_theta, rx_xy, sign)
    elif lane == "topology":
        geom = row["metadata"]
        rx_xy = np.asarray(geom["rx_xy"])
        if geom["tx_kind"] == "plane_wave":
            theta = np.deg2rad(geom["tx_angles_deg"])
            b, s, kernel = disk_ports(n, side, k, theta, rx_xy, 1)
        else:
            tx_xy = np.asarray(geom["tx_xy"])
            dist = np.linalg.norm(centers[:, None] - tx_xy[None, :], axis=-1)
            b = .25j * hankel1(0, k * dist) * np.asarray(geom["tx_gain"])
            s, kernel = disk_receiver(n, side, k, rx_xy), disk_kernel(n, k, side)
    else:
        raise ValueError("Fresnel needs a separately qualified empty-chamber calibration at the new grid")
    initial = fit["m_init"]
    if not np.all(initial == initial.flat[0]):
        raise ValueError("The archived nonconstant initialization needs a registered regridding rule")
    return dict(fit, n=n, b=b, s=s, kernel=kernel, centers=centers,
                m_init=np.full(n*n, initial.flat[0], dtype=np.float64))


def prepare(out, lanes, base_grids=(24, 32, 48)):
    rows = []
    if "base" in lanes:
        rows.extend(base_observations(out, base_grids))
    if "austria" in lanes:
        cases = archive_observations(out, "austria", PART1 / "inputs/archive", "manifest.json",
                                     "va_cie_part1_austria6; Zhong Austria template",
                                     lambda ident, row: row["suite"] == "austria_6")
        if len(cases) != 6:
            raise ValueError("Expected six inherited Austria conditions")
        rows.extend(cases)
    if "part1" in lanes:
        cases = archive_observations(out, "part1", PART1 / "inputs/primary", "manifest.json",
                                     "va_cie_part1_fresh20; 128² or 160² parent fine VIE",
                                     lambda ident, row: True)
        if len(cases) != 60 or len({case["unit"] for case in cases}) != 20:
            raise ValueError("Expected 60 Part 1 channels groups from 20 independent materials")
        rows.extend(cases)
    if "fresnel" in lanes:
        cases = archive_observations(out, "fresnel", CARVE / "online", "manifest_fresnel.json",
                                     "carve2_fresnel22_r02; Institut Fresnel raw chamber data",
                                     lambda ident, row: True)
        if len(cases) != 22 or len({case["unit"] for case in cases}) != 5:
            raise ValueError("Expected 22 Fresnel fit views from five physical configurations")
        rows.extend(cases)
    manifest = out / "manifest.json"
    original = read_json(manifest)["observations"] if manifest.exists() else []
    merged = {case["id"]: case for case in original if case["lane"] not in lanes}
    merged.update({case["id"]: case for case in rows})
    write_json(manifest, dict(schema="dir4_online_v1", cell_order="x,y,component",
                              measured_order="tx,rx", lag_order="x,y; zero at (n-1,n-1)",
                              observations=list(merged.values())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lanes", nargs="+", choices=("base", "austria", "part1", "fresnel"),
                        default=("base", "austria", "part1", "fresnel"))
    parser.add_argument("--base-grids", type=int, nargs="+", default=(24, 32, 48))
    options = parser.parse_args()
    selected = prepare(options.out.resolve(), options.lanes, options.base_grids)
    print(f"Prepared {len(selected)} fit-only observation grid views in {options.out}")
