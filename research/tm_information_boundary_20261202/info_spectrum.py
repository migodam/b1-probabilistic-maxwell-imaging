"""Truth-state full-wave regional spectra and angular sampling controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import process_time, perf_counter

import numpy as np
from scipy.linalg import eigh

from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, REGIONS, SIZES, SPECIMENS,
    angular_indices, load_observation, obs_id, prefix, relative, save_arrays, write_csv,
)


def tile_labels(side, tiles):
    j = ((np.arange(side) + .5) * tiles / side).astype(int)
    return (j[:, None] * tiles + j[None, :]).ravel()


def build_information_columns(truth, tiles, regions=REGIONS):
    """Region-constant tiles with each coefficient's L2 norm equal to regional RMS."""
    side = int(truth["side"])
    labels = tile_labels(side, tiles)
    tx, rx = truth["tx_total"], truth["rx_total"]
    mass = float(truth["coeff"]) * (1 + 1j * float(truth["loss"]))
    out, roles, cell, area = [], [], [], []
    for region in regions:
        fraction = truth[region].ravel()
        total = fraction.sum()
        if total == 0:
            continue
        # Exclude only unresolved slivers (< one fine cell equivalent).
        # Report the area retained, because boundaries can cross two tiles.
        for tile in np.unique(labels):
            points = np.flatnonzero((labels == tile) & (fraction > 0))
            w = fraction[points]
            if w.sum() < 1:
                continue
            col = tx[points].T @ (w[:, None] * rx[points])
            out.append(mass * np.sqrt(total / w.sum()) * col)
            roles.append(region)
            cell.append(tile)
            area.append(w.sum() / total)
    return np.stack(out, axis=-1), np.asarray(roles), np.asarray(cell), np.asarray(area)


def symmetric_eig(g):
    return eigh((g + g.T) / 2, check_finite=False)


def values_of(g):
    vals = eigh((g + g.T) / 2, eigvals_only=True, check_finite=False)
    return np.sqrt(np.clip(vals, 0, None))[::-1]


def spectrum_rows(jac, roles, tiles_id, frac, obs, tx, rx, specimen, size, aperture, noise, tiles, amplitude):
    ix, iy = angular_indices(tx, obs.tx), angular_indices(rx, obs.rx)
    j = jac[ix][:, iy].reshape(-1, jac.shape[-1])
    # Re and Im each have variance sigma^2/2 under the stated circular noise
    # scale. Noise directions in this experiment are conditioned on total norm.
    scale = amplitude * np.sqrt(2) / obs.sigma
    gram = (j.real.T @ j.real + j.imag.T @ j.imag) * scale**2
    rows, spectra = [], {}
    for name in REGIONS:
        ids = np.flatnonzero(roles == name)
        if not ids.size:
            continue
        complement = np.flatnonzero(roles != name)
        block = gram[np.ix_(ids, ids)]
        direct = values_of(block)
        u, q = symmetric_eig(gram[np.ix_(complement, complement)])
        visible = u > 1
        cross = gram[np.ix_(ids, complement)] @ q[:, visible]
        conditional = values_of(block - (cross / u[visible]) @ cross.T)
        fixed_nuisance = u > (1/noise)**2
        fixed_cross = gram[np.ix_(ids, complement)] @ q[:, fixed_nuisance]
        reference = values_of(block - (fixed_cross / u[fixed_nuisance]) @ fixed_cross.T)
        row = {
            "obs_id": obs.id, "specimen": specimen, "size": size, "aperture": aperture,
            "noise_pct": noise, "region": name, "tile_side": tiles, "unit_rms": amplitude,
            "tiles_used": len(ids), "area_retained": float(frac[ids].sum()),
            "outside_visible_rank": int(visible.sum()),
            "visible_fixed": int((direct > 1).sum()),
            "visible_conditional": int((conditional > 1).sum()),
            "visible_conditional_reference_n01": int((reference > 1).sum()),
            "peak_snr_fixed": float(direct[0]), "peak_snr_conditional": float(conditional[0]),
            "median_snr_fixed": float(np.median(direct)),
            "median_snr_conditional": float(np.median(conditional)),
            "ports": int(j.shape[0]), "sigma_complex": obs.sigma,
        }
        rows.append(row)
        spectra[f"a{aperture}_n{noise:02d}_{name}_fixed"] = direct
        spectra[f"a{aperture}_n{noise:02d}_{name}_conditional"] = conditional
        spectra[f"a{aperture}_n{noise:02d}_{name}_conditional_reference_n01"] = reference
        spectra[f"{name}_tile_id"] = tiles_id[ids]
        spectra[f"{name}_area_fraction"] = frac[ids]
    return rows, spectra


def interpolation_matrix(input_angles, prediction_angles):
    n = len(input_angles)
    modes = np.fft.fftfreq(n) * n
    harmonics = np.exp(1j * np.outer(prediction_angles-input_angles[0], modes))
    return np.fft.fft(harmonics, axis=1) / n


def angular_audit(truth, held):
    y = truth["Y_clean"]
    n = y.shape[0]
    modes = np.abs(np.fft.fftfreq(n)*n)
    ka = float(truth["k"]) / 2
    out = {
        "ka": ka, "cut_mode": int(np.ceil(ka)),
        "full_count": n, "nyquist_full_count_one_axis": int(2*np.ceil(ka)+1),
        "tail_tx_beyond_ceil_ka": relative(np.fft.fft(y, axis=0)[modes > np.ceil(ka)],
                                         np.fft.fft(y, axis=0)),
        "tail_rx_beyond_ceil_ka": relative(np.fft.fft(y, axis=1)[:, modes > np.ceil(ka)],
                                         np.fft.fft(y, axis=1)),
    }
    for step in (1, 2, 4):
        a, b = truth["tx_angles"][::step], truth["rx_angles"][::step]
        clean = y[::step, ::step]
        f = interpolation_matrix(a, held["tx_held_angles"])
        g = interpolation_matrix(b, held["rx_held_angles"])
        tag = f"p{len(a)}"
        # Train/held grids are periodic, even if the first sample is not -π.
        out[f"{tag}_holdout_tx"] = relative(f @ clean-held["Y_tx"][:, ::step], held["Y_tx"][:, ::step])
        out[f"{tag}_holdout_rx"] = relative(clean @ g.T-held["Y_rx"][::step], held["Y_rx"][::step])
        out[f"{tag}_holdout_both"] = relative(f @ clean @ g.T-held["Y_both"], held["Y_both"])
    return out


def run(job):
    specimen, size, tiles, amplitude, artifact, out = job
    wall, cpu = perf_counter(), process_time()
    case_id = prefix(specimen, size)
    source = artifact / "truth" / f"{case_id}.npz"
    if not source.is_file():
        return [], []
    with np.load(source) as truth, np.load(artifact / "heldout" / f"{case_id}.npz") as held:
        jac, roles, tids, frac = build_information_columns(truth, tiles)
        tx, rx = truth["tx_angles"], truth["rx_angles"]
        sampling = dict(specimen=specimen, size=size, **angular_audit(truth, held))
        rows, arrays = [], {}
        for aperture in APERTURES:
            for noise in NOISES:
                identifier = obs_id(specimen, size, aperture, noise)
                obs = load_observation(artifact, identifier)
                metrics, spectrum = spectrum_rows(
                    jac, roles, tids, frac, obs, tx, rx, specimen, size, aperture, noise, tiles, amplitude,
                )
                rows.extend(metrics)
                arrays.update(spectrum)
        sampling["case_cpu_s"] = process_time()-cpu
        sampling["case_wall_s"] = perf_counter()-wall
        for row in rows:
            row["truth_side"] = int(truth["side"])
        save_arrays(out / f"{case_id}__tiles{tiles}.npz", **arrays)
        print(case_id, f"{sampling['case_cpu_s']:.2f} CPU s", flush=True)
        return rows, [sampling]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=type(ARTIFACT), default=ARTIFACT)
    parser.add_argument("--out", type=type(HERE), default=HERE / "results/info")
    parser.add_argument("--tiles", type=int, default=12)
    parser.add_argument("--amp", type=float, default=.10)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--specimens", default=",".join(SPECIMENS))
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    opts = parser.parse_args()
    jobs = [(s, k, opts.tiles, opts.amp, opts.artifact, opts.out)
            for s in opts.specimens.split(",") for k in map(float, opts.sizes.split(","))]
    rows, angles = [], []
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        for r, a in pool.map(run, jobs):
            rows.extend(r)
            angles.extend(a)
    write_csv(opts.out / f"regional_tiles{opts.tiles}.csv", rows)
    write_csv(opts.out / "angular.csv", angles)


if __name__ == "__main__":
    main()
