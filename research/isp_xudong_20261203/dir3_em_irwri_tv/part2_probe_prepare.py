"""Restrict saved Part 2 measurements to new source and receiver folds."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.ndimage import binary_fill_holes
from threadpoolctl import threadpool_limits

from gate1_run import HERE
from prepare import PART2

sys.path.insert(0, str(PART2))
from multiband_data import load_offline, load_online, track


PROBES = (
    ("part2_main_0014__6l", (4,), "single"),
    ("part2_main_0012__6l", (6,), "single"),
    ("part2_main_0012__6l", (1, 3, 6), "continuation"),
)
SIDE = 96
WALL_CAP = 75.


def create_views(item, output):
    original, frequencies, schedule = item
    root = PART2 / "dataset_multiband"
    prefix = original + "__probe_" + "_".join(map(str, frequencies))
    online = load_online(root, original, SIDE, frequencies=frequencies)
    offline = load_offline(root, original, SIDE)
    truth_by_f = {band.electrical: band for band in offline.bands}
    shape = (SIDE, SIDE)
    material = offline.material.reshape(shape)
    weak = material < .05 * material.max()
    cavity = binary_fill_holes(~weak) & weak
    for band in online.bands:
        frequency = band.electrical
        ref = truth_by_f[frequency]
        nr, ns = band.Y.shape
        heldout_incident = track.source_matrix(online.centers, frequency, ref.heldout_angles)
        sources = np.r_[band.tx_index, ref.heldout_index]
        if len(np.unique(sources)) != len(sources):
            raise ValueError("Colliding heldout source IDs")
        tx = np.r_[band.tx_angles, ref.heldout_angles]
        tx_geometry = np.c_[np.cos(tx), np.sin(tx)]
        fit_rx = np.arange(nr) % 6 != 5
        fit_tx = np.arange(len(sources)) < ns
        measured = np.hstack((band.mask, np.ones_like(ref.y_holdout_clean, dtype=bool)))
        train_mask = fit_rx[:, None] & fit_tx[None, :] & measured
        kernel = track.make_kernel(SIDE, frequency)
        noise = np.where(band.mask, band.Y - ref.clean, 0.0)[fit_rx]
        public = dict(B=band.B, S=band.S[fit_rx], Y=np.where(band.mask, band.Y, 0.0)[fit_rx],
                      mask=band.mask[fit_rx], centers=online.centers, shape=np.array(shape),
                      k0=np.asarray(band.k), radius=np.asarray(online.radius), kernel0=kernel,
                      lower=np.asarray(0.), upper=np.asarray(20.), roi_mask=online.roi_mask,
                      measured=np.asarray(False), loss=np.asarray(0.), tx_kind=np.asarray("plane_wave"),
                      tx_geometry=tx_geometry[:ns], rx_geometry=band.rx_xy[fit_rx],
                      source_ids=sources[:ns], receiver_ids=band.rx_index[fit_rx],
                      delta=np.asarray(np.linalg.norm(noise)), m_init=np.zeros(SIDE**2))
        private = dict(B=np.hstack((band.B, heldout_incident)), S=band.S,
                       Y=np.hstack((ref.clean, ref.y_holdout_clean)),
                       source_ids=sources, receiver_ids=band.rx_index, train_mask=train_mask,
                       source_only=fit_rx[:, None] & ~fit_tx[None, :] & measured,
                       receiver_only=~fit_rx[:, None] & fit_tx[None, :] & measured,
                       double=~fit_rx[:, None] & ~fit_tx[None, :] & measured,
                       tx_geometry=tx_geometry, rx_geometry=band.rx_xy,
                       material=material, interior=~weak, background=weak & ~cavity, cavity=cavity)
        for kind, arrays in (("online", public), ("offline", private)):
            np.savez_compressed(output / kind / f"{prefix}--{frequency}.npz", **arrays)
    return dict(id=prefix, originals=[original], bands=list(map(str, frequencies)), group="part2_probe",
                cluster=original, schedule=schedule, wall_cap_s=WALL_CAP, probe=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "gate1_probes" / "data")
    args = parser.parse_args()
    started, cpu = perf_counter(), process_time()
    for folder in ("online", "offline"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        cases = [create_views(item, args.out) for item in PROBES]
    meta = dict(cases=cases, setup_wall_s=perf_counter() - started,
                setup_cpu_s=process_time() - cpu)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
