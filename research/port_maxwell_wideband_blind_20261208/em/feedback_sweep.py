"""Re-evaluate exposed control impedances through physical passive matching circuits."""

import argparse
import json
from pathlib import Path

import numpy as np

from forward_gate import SIGMA
from pec_vie import compute_waves, gate, part_hermitian


HERE = Path(__file__).resolve().parent


def run(folder):
    numbers = sorted(int(path.stem.removeprefix("mesh_n")) for path in folder.glob("mesh_n*.npz"))
    coarse, fine = [dict(np.load(folder / f"mesh_n{n}.npz")) for n in numbers[-2:]]
    ids = np.triu_indices(len(fine["z"]))
    is_cross = (ids[0] % 2) != (ids[1] % 2)
    groups = {"all": ids, "cross": (ids[0][is_cross], ids[1][is_cross]), "co": (ids[0][~is_cross], ids[1][~is_cross])}
    rows = []
    for zref in (.08, .25, .50, .75, 1., 1.5, 2., 3.):
        for loss in (.0, .35, 1.05):
            for reactance in (0., -1., 1.):
                increment = (loss + 1j*reactance) * np.eye(len(fine["z"]))
                z = fine["z"]+increment
                w = compute_waves(z, fine["dz"], zref)
                drop = compute_waves(z, fine["dz"], zref, drop_feedback=True)
                cw = compute_waves(coarse["z"]+increment, coarse["dz"], zref)
                co_drop = compute_waves(coarse["z"]+increment, coarse["dz"], zref, drop_feedback=True)
                loop = np.linalg.solve(z, fine["dz"])
                rec = dict(reference=zref, extra_series_loss=loss, extra_series_reactance=reactance,
                           passivity_loaded_min=float(np.linalg.eigvalsh(part_hermitian(z+fine["dz"]))[0]),
                           max_singular_value=float(np.linalg.norm(w, 2)), drop_max_sv=float(np.linalg.norm(drop, 2)),
                           loop_norm=float(np.linalg.norm(loop, 2)),
                           loop_spectral_radius=float(max(abs(np.linalg.eigvals(loop)))),
                           min_singular_loop_denominator=float(np.linalg.svd(np.eye(len(z))+loop, compute_uv=False)[-1]))
                for name, mask in groups.items():
                    rec[name] = gate(cw-w, co_drop-cw, mask, SIGMA)
                    signal = w[mask]-drop[mask]
                    rec[name]["finest_omission_sigma"] = float(np.sqrt(np.mean(abs(signal)**2))/SIGMA)
                    rec[name]["raw_scattering_rms"] = float(np.sqrt(np.mean(abs(w[mask])**2)))
                    rec[name]["effective_receiver_snr_db"] = float(20*np.log10(rec[name]["raw_scattering_rms"]/SIGMA))
                rows.append(rec)
    return dict(coarse_n=numbers[-2], fine_n=numbers[-1], sigma=SIGMA, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "pilot")
    parser.add_argument("--out", type=Path, default=HERE / "matching_sweep.json")
    args = parser.parse_args()
    evidence = run(args.folder)
    args.out.write_text(json.dumps(evidence,indent=2)+"\n")
    print("mesh pair", evidence["coarse_n"], evidence["fine_n"])
    for row in evidence["cases"]:
        if not row["extra_series_loss"] and not row["extra_series_reactance"]:
            print(row["reference"], *[(name, round(row[name]["grid_sigma"],3),
                                       round(row[name]["finest_omission_sigma"],3),
                                       round(row[name]["whitened_cosine"],3)) for name in ("cross","co")])
