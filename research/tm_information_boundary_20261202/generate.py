"""Generate original-frequency observations and seal offline truth separately."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

import numpy as np

if __package__:
    from .physics import ROOT, TMOperator
    from .specimens import BOUNDS, LOSS, RX_RADIUS, SPECIMENS, WIDTH, render
else:
    from physics import ROOT, TMOperator
    from specimens import BOUNDS, LOSS, RX_RADIUS, SPECIMENS, WIDTH, render


OUTPUT = ROOT / ".artifacts" / "tm_information_boundary_20261202"
SIZES = (1, 2.5, 4, 6)
APERTURES = (360, 180, 90)
NOISE = (0.01, 0.10, 0.25)
N_TRAIN = 80
STEP = 2 * np.pi / N_TRAIN
TRAIN_ANGLES = (np.arange(N_TRAIN) + .5) * STEP - np.pi
HELD_TX = TRAIN_ANGLES[2::5] + .27 * STEP
HELD_RX = TRAIN_ANGLES[2::5] + .63 * STEP
SEED = 20261202071


def size_id(d):
    value = f"{float(d):.3f}".rstrip("0")
    if value.endswith("."):
        value += "0"
    return "d" + value.replace(".", "p")


def case_id(specimen, d):
    return f"{specimen}__{size_id(d)}"


def angle_index(aperture, angles=TRAIN_ANGLES):
    return np.flatnonzero(abs(angles) < np.deg2rad(aperture / 2))


def observation_id(specimen, d, aperture, noise):
    return f"{case_id(specimen, d)}__a{aperture}__n{round(100 * noise):02d}"


def make_operator(d, side, tx_angles=TRAIN_ANGLES, rx_angles=TRAIN_ANGLES,
                  *, quadrature="deconvolved", rtol=4e-9, dense_limit=8500):
    return TMOperator(side, WIDTH, 2 * np.pi * float(d), tx_angles, rx_angles, RX_RADIUS,
                      LOSS, quadrature=quadrature, receiver_order=4, bounds=BOUNDS,
                      rtol=rtol, dense_limit=dense_limit)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(record, handle, indent=2)
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def condition_solves(op, state):
    return {"setup_wall_s": op.setup_wall_s, "setup_cpu_s": op.setup_cpu_s,
            "solve_wall_s": state.forward_wall_s, "solve_cpu_s": state.forward_cpu_s,
            "linear_error": state.linear_error, "counts": dict(op.counts),
            "side": op.side, "nonzero_material_cells": int(np.count_nonzero(state.m))}


def observation_arrays(specimen, d, clean, inverse_side, inverse_quadrature):
    key = np.random.SeedSequence([SEED, SPECIMENS.index(specimen), round(float(d) * 1000)])
    rng = np.random.default_rng(key)
    master_draw = (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)) / np.sqrt(2)
    for aperture in APERTURES:
        index = angle_index(aperture)
        selection = np.ix_(index, index)
        y = clean[selection]
        draw = master_draw[selection]
        unit_draw = draw / np.linalg.norm(draw)
        scale = np.linalg.norm(y)
        for noise in NOISE:
            radius = noise * scale
            obs_id = observation_id(specimen, d, aperture, noise)
            yield obs_id, dict(Y=y + radius * unit_draw, tx_angles=TRAIN_ANGLES[index],
                               rx_angles=TRAIN_ANGLES[index], tx_ids=index, rx_ids=index,
                               width=WIDTH, k=2 * np.pi * d, rx_radius=RX_RADIUS, loss=LOSS,
                               bounds=np.array(BOUNDS), radius=radius, sigma=radius / np.sqrt(y.size),
                               noise=noise, aperture=aperture, diameter_wavelengths=d, obs_id=obs_id,
                               inverse_side=inverse_side, inverse_quadrature=inverse_quadrature)


def generate_case(specimen, d, output=OUTPUT, *, fine_side=144, check_side=96,
                  subpixels=9, quadrature="deconvolved", inverse_side=None,
                  inverse_quadrature="deconvolved", dense_limit=8500, overwrite=False):
    cid = case_id(specimen, d)
    receipt = output / "logs" / f"{cid}.json"
    paths = [output / split / f"{cid}.npz" for split in ("truth", "heldout")]
    online_paths = [output / "online" / f"{observation_id(specimen, d, a, n)}.npz"
                    for a in APERTURES for n in NOISE]
    if not overwrite and receipt.exists() and all(p.is_file() for p in (*paths, *online_paths)):
        print(f"{cid}: already sealed", flush=True)
        return json.loads(receipt.read_text())
    if not overwrite and any(p.is_file() for p in online_paths):
        raise RuntimeError(f"{cid} has partially sealed observations. Use a fresh output or verify and rerun with --overwrite.")

    wall, cpu = perf_counter(), process_time()
    tx = np.concatenate((TRAIN_ANGLES, HELD_TX))
    rx = np.concatenate((TRAIN_ANGLES, HELD_RX))
    raster = render(specimen, fine_side, subpixels)
    op = make_operator(d, fine_side, tx, rx, quadrature=quadrature, dense_limit=dense_limit)
    state = op.state(raster.m)
    clean = state.data[:N_TRAIN, :N_TRAIN]
    record = dict(case_id=cid, specimen=specimen, diameter_wavelengths=float(d), quadrature=quadrature,
                  subpixels=subpixels, primary=condition_solves(op, state))
    inverse_side = int(inverse_side) if inverse_side is not None else (32 if d < 4 else 48)
    print(f"{cid}: primary {fine_side}² {record['primary']['solve_wall_s']:.2f}s; "
          f"residual {state.linear_error:.2g}", flush=True)

    if check_side:
        subpixels_check = subpixels + 2
        check = make_operator(d, check_side, quadrature=quadrature, dense_limit=dense_limit)
        lower = check.state(render(specimen, check_side, subpixels_check).m, need_rx=False)
        record["mesh_check"] = {"subpixels": subpixels_check, **condition_solves(check, lower)}
        record["relative_check_field_difference"] = {}
        for ap in APERTURES:
            index = angle_index(ap)
            select = np.ix_(index, index)
            difference = np.linalg.norm(lower.data[select] - clean[select]) / np.linalg.norm(clean[select])
            record["relative_check_field_difference"][str(ap)] = float(difference)
        record["relative_check_field_difference"]["independent"] = True

    save_npz(paths[0], case_id=cid, m=raster.m, strong=raster.strong, weak=raster.weak,
             cavity=raster.cavity, background=raster.background, tx_total=state.tx_total[:, :N_TRAIN],
             rx_total=state.rx_total[:, :N_TRAIN], Y_clean=clean, tx_angles=TRAIN_ANGLES,
             rx_angles=TRAIN_ANGLES, width=WIDTH, rx_radius=RX_RADIUS, loss=LOSS, k=op.k,
             coeff=op.coeff, side=fine_side, quadrature=quadrature, subpixels=subpixels,
             diameter_wavelengths=d, linear_error=state.linear_error)
    save_npz(paths[1], case_id=cid, Y=state.data, Y_tx=state.data[N_TRAIN:, :N_TRAIN],
             Y_rx=state.data[:N_TRAIN, N_TRAIN:], Y_both=state.data[N_TRAIN:, N_TRAIN:],
             tx_angles=tx, rx_angles=rx, tx_held_angles=HELD_TX, rx_held_angles=HELD_RX,
             tx_is_heldout=np.arange(tx.size) >= N_TRAIN, rx_is_heldout=np.arange(rx.size) >= N_TRAIN)
    for obs_id, arrays in observation_arrays(specimen, d, clean, inverse_side, inverse_quadrature):
        save_npz(output / "online" / f"{obs_id}.npz", **arrays)
    record["wall_s"] = perf_counter() - wall
    record["cpu_s"] = process_time() - cpu
    save_json(receipt, record)
    print(f"{cid}: sealed nine online observations in {record['wall_s']:.2f}s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specimen", choices=SPECIMENS, action="append")
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fine-side", type=int, default=144)
    parser.add_argument("--check-side", type=int, default=96)
    parser.add_argument("--subpixels", type=int, default=9)
    parser.add_argument("--quadrature", choices=("square", "disk", "deconvolved"), default="deconvolved")
    parser.add_argument("--inverse-side", type=int)
    parser.add_argument("--inverse-quadrature", choices=("square", "disk", "deconvolved"), default="deconvolved")
    parser.add_argument("--dense-limit", type=int, default=8500)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for d in map(float, args.sizes.split(",")):
        for specimen in args.specimen or SPECIMENS:
            generate_case(specimen, d, args.output, fine_side=args.fine_side, check_side=args.check_side,
                          subpixels=args.subpixels, quadrature=args.quadrature, inverse_side=args.inverse_side,
                          inverse_quadrature=args.inverse_quadrature, dense_limit=args.dense_limit,
                          overwrite=args.overwrite)


if __name__ == "__main__":
    main()
