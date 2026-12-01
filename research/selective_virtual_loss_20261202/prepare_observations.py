"""Derive public Stage 1 observations and seal independent clean scoring ports."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
TM_PATH = PROJECT / "research/tm_scattering_pathology_20261202"
LD_PATH = PROJECT / ".artifacts/multifrequency_loss_dispersion_20261202"
CASE_NAMES = ("closed_shell", "open_cavity", "strong_weak", "austria_eps4",
              "austria_eps5", "austria_eps6", "austria_eps7", "multibody_3p5l")
N = 32
K = 2 * np.pi
C0 = 299_792_458.
FREQUENCY = 3.0e9


def rms(z):
    return np.sqrt(np.mean(abs(z) ** 2))


def partition(stage, case, parent, width, upper, incident_scale, clean, standardized_noise,
              views, independent, source_angles, receivers, offline, archived=None):
    """The online archive receives only fitting ports and their public coordinates."""
    records = []
    case_metadata = dict(
        Y_clean=clean, source_angles=source_angles, receivers_xy=receivers, n=N, width=width,
        k=K, incident_scale=incident_scale, held_source_rx=independent["held_source_rx"],
        held_source_tx=independent["held_source_tx"], held_receiver_rx=independent["held_receiver_rx"],
        held_receiver_tx=independent["held_receiver_tx"],
        both_held_rx=independent["held_receiver_rx"], both_held_tx=independent["held_source_tx"],
    )
    for aperture, (rows, cols) in views.items():
        key = f"{case}__{aperture}"
        actual = clean[np.ix_(rows, cols)]
        sigma = .10 * rms(actual)
        if archived is None:
            measured = actual + sigma * standardized_noise[np.ix_(rows, cols)]
        else:
            with np.load(archived[aperture], allow_pickle=False) as obs:
                measured = obs["Y"]
                np.testing.assert_array_equal(obs["tx_angles"], source_angles[cols])
                np.testing.assert_array_equal(obs["rx_xy"], receivers[rows])
                assert measured.dtype == np.dtype(np.complex128)
                assert np.isclose(float(obs["noise_sigma"]), sigma, rtol=1e-14)
                np.testing.assert_array_equal(
                    actual + float(obs["noise_sigma"]) * standardized_noise[np.ix_(rows, cols)], measured,
                )
                sigma = float(obs["noise_sigma"])

        np.savez_compressed(stage / f"public/{key}.npz", Y=measured, tx_angles=source_angles[cols],
                            rx_xy=receivers[rows], n=N, width=width, k=K, upper=upper,
                            incident_scale=incident_scale, noise_relative=.10, noise_sigma=sigma,
                            observation_id=key)
        case_metadata[f"train_{aperture}_rx"] = rows
        case_metadata[f"train_{aperture}_tx"] = cols
        assert not np.intersect1d(cols, independent["held_source_tx"]).size
        assert not np.intersect1d(rows, independent["held_receiver_rx"]).size
        records.append(dict(
            observation_id=key, case=case, parent=parent, aperture=aperture, n=N, width=width, k=K,
            upper=upper, incident_scale=incident_scale, nominal_noise_relative=.10, noise_sigma=sigma,
            realized_noise_relative=float(rms(measured - actual)/rms(actual)), shape=list(actual.shape),
            train_rx=rows.tolist(), train_tx=cols.tolist(),
            independent_ports={name: ids.tolist() for name, ids in independent.items()},
        ))

    np.savez_compressed(stage / f"private/{case}.npz", **offline, **case_metadata)
    return records


def tm_archive(stage, parent_path):
    sys.path.insert(0, str(parent_path))
    from fine import FineTM
    from physics import points
    from specimens import coarsen

    archive = parent_path / "data"
    views = {"full": (np.arange(32), np.arange(16)), "half": (np.arange(16), np.arange(8))}
    independent = dict(held_source_rx=np.arange(32), held_source_tx=np.arange(16, 24),
                       held_receiver_rx=np.arange(32, 48), held_receiver_tx=np.arange(16))
    fine_x, fine_y = points(96, 3.2).T
    ring_domain = fine_y < .4 * 2.5 / (np.hypot(.30, .80) + .20 + .60)
    c_tips = abs(np.arctan2(fine_y, fine_x)) < np.deg2rad(60.)
    fine_operator = None
    records, acquisition = [], {}
    for case in CASE_NAMES[:-1]:
        family = "austria" if case.startswith("austria") else case
        with np.load(archive / f"private/{family}.npz", allow_pickle=False) as info:
            clean = info["Y_clean"]
            direction = info["standardized_noise_full"]
            sources, receivers = info["source_angles"], info["receivers_xy"]
            offline = {key: info[key] for key in (
                "chi_true", "chi_fine", "support_fraction", "strong_fraction", "cavity_fraction",
                "feature_fraction", "annulus_fraction", "E2_map",
            )}

        archived = {aperture: archive / f"public/{family}__{aperture}.npz" for aperture in views}
        parent = f"tm_scattering_pathology_20261202/{family}__{{full,half}}"
        truth_scales = (1., 1.)
        if family == "austria":
            eps = int(case[-1])
            scale = (eps - 1) / 4
            offline["chi_true"] *= scale
            offline["chi_fine"] *= scale
            ring = np.where(ring_domain, offline["chi_fine"].ravel(), 0.)
            mode_a = coarsen(ring)
            mode_b = coarsen(offline["chi_fine"].ravel() - ring)
            if eps != 5:
                if fine_operator is None:
                    fine_operator = FineTM(96, 3.2, K, sources, receivers)
                result = fine_operator.solve(offline["chi_fine"].ravel())
                clean = result["Y"]
                offline["E2_map"] = np.mean(abs(result["U"])**2, axis=1).reshape(96, 96)
                acquisition[case] = {key: result[key] for key in (
                    "max_relative_residual", "cpu_s", "wall_s", "gmres_iterations",
                )}
                archived = None
                parent = "tm_scattering_pathology_20261202/austria geometry, array and noise direction"
            mode_names = ("ring", "two_disks")
        elif family == "open_cavity":
            mode_b = coarsen(np.where(c_tips, offline["chi_fine"].ravel(), 0.))
            mode_a = offline["chi_true"] - mode_b
            mode_names = ("outer_wall", "tip_arcs")
            offline["gap_fill_mode"] = 4. * offline["feature_fraction"]
        elif family == "closed_shell":
            mode_a = 4.5 * offline["strong_fraction"]
            mode_b = .60 * offline["feature_fraction"]
            mode_names = ("wall", "weak_core")
        else:
            mode_a = 5. * offline["strong_fraction"]
            mode_b = .40 * offline["feature_fraction"]
            mode_names = ("strong_cylinder", "weak_cylinder")
        modes = np.stack((mode_a, mode_b), axis=1)
        np.testing.assert_allclose(modes @ truth_scales, offline["chi_true"], rtol=0., atol=5e-15)
        offline.update(modes=modes, truth_scales=truth_scales, mode_names=mode_names)
        records += partition(stage, case, parent, 3.2, 6., 1., clean, direction, views,
                             independent, sources, receivers, offline, archived)
        print(f"sealed {case} full, half and orthogonal held ports", flush=True)
    return records, acquisition


def multibody_fractions(width, n):
    """Cell-average the archived LD26 analytic drawing in wavelength units."""
    axis = (np.arange(n) + .5) * width / n - width / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    offsets = ((np.arange(16) + .5) / 16 - .5) * (width/n)
    wavelength = C0 / FREQUENCY
    strong = np.zeros_like(x)
    weak = np.zeros_like(x)
    high_circles = ((-1.75*wavelength+.039, -.024, .039), (-.037, .047, .041),
                    (.066, -.033, .035), (1.75*wavelength-.031, .027, .031))
    low_circles = ((-.047, -.058, .024), (.057, .057, .023))

    def union(circles, x_at, y_at):
        return np.logical_or.reduce([
            (x_at - cx)**2 + (y_at - cy)**2 <= radius**2 for cx, cy, radius in circles
        ])

    for oy in offsets:
        for ox in offsets:
            strong += union(high_circles, (x + ox)*wavelength, (y + oy)*wavelength)
            weak += union(low_circles, (x + ox)*wavelength, (y + oy)*wavelength)
    return strong.ravel()/len(offsets)**2, weak.ravel()/len(offsets)**2


def right_half(angles):
    wrapped = (angles + np.pi) % (2*np.pi) - np.pi
    return (wrapped >= -np.pi/2-1e-12) & (wrapped < np.pi/2-1e-12)


def ld_archive(stage, parent_path):
    case, width = "multibody_3p5l", 3.8
    acquisition = json.loads((parent_path / "acquisition.json").read_text(encoding="utf-8"))
    source_angles = np.asarray(acquisition["source_angles_rad"]) + np.pi
    rx_xy = np.asarray(acquisition["receiver_xy_m"]) / (C0 / FREQUENCY)
    r_full = np.asarray(acquisition["train_receiver_indices"])
    s_full = np.asarray(acquisition["train_source_indices"])
    r_held = np.asarray(acquisition["held_receiver_indices"])
    s_held = np.asarray(acquisition["held_source_indices"])
    views = {
        "full": (r_full, s_full),
        "half": (r_full[right_half(np.arctan2(rx_xy[:, 1], rx_xy[:, 0]))[r_full]],
                 s_full[right_half(source_angles)[s_full]]),
    }
    independent = dict(held_source_rx=r_full, held_source_tx=s_held,
                       held_receiver_rx=r_held, held_receiver_tx=s_full)
    parent_id = "ld26_multibody_3p5l__A__h50"
    with np.load(parent_path / f"observations/{parent_id}.npz", allow_pickle=False) as data:
        freq_index, = np.flatnonzero(data["f_ghz"] == FREQUENCY/1e9)
        clean = data["clean"][freq_index]
        noise = data["noise"][freq_index] / acquisition["noise_complex_rms"]
        real_contrast = data["region_q"][freq_index].real
    strong, weak = multibody_fractions(width, N)
    modes = np.stack((real_contrast[0] * strong, real_contrast[1] * weak), axis=1)
    zeros = np.zeros(N**2)
    offline = dict(chi_true=modes.sum(axis=1), modes=modes, support_fraction=strong+weak,
                   strong_fraction=strong, feature_fraction=weak, cavity_fraction=zeros,
                   annulus_fraction=zeros, truth_scales=(1., 1.), mode_names=("strong_bodies", "weak_bodies"))
    records = partition(stage, case, parent_id, width, 7., acquisition["applied_amplitude"],
                        clean, noise, views, independent, source_angles, rx_xy, offline)
    print(f"sealed {case} full, half and orthogonal held ports", flush=True)
    return records


def run(stage, parent_tm, parent_ld26):
    for split in ("public", "private"):
        (stage / split).mkdir(parents=True, exist_ok=True)
    records, generated = tm_archive(stage, parent_tm)
    records += ld_archive(stage, parent_ld26)
    families = {case: "austria" if case.startswith("austria") else case for case in CASE_NAMES}
    manifest = dict(schema=1, observations=records, newly_computed_96_square=generated,
                    specimen_family=families, offline_never_given_to_solver=True)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent-tm", type=Path, default=TM_PATH)
    parser.add_argument("--parent-ld26", type=Path, default=LD_PATH)
    cli = parser.parse_args()
    run(cli.out, cli.parent_tm, cli.parent_ld26)
