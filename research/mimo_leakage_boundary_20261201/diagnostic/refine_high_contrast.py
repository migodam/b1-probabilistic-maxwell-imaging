"""Inspect mesh sensitivity of two high-contrast shell settings."""

import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg.lapack import zgecon
from threadpoolctl import threadpool_limits

from diagnostic.collect import UPPER, solve_case
from diagnostic.design import BANDS, GRADES, local_series, specimen, target_cells
from simulation.loaded_vie import LoadedVIE

SELECT = {"shell_d110_chi4.5", "shell_d200_chi4.5"}
OUT = Path(__file__).resolve().parents[1] / "results" / "high_contrast_refinement.json"


def compute():
    rows = []
    spec = specimen(12)
    with threadpool_limits(1):
        for side in (32, 64, 96, 128):
            for band in BANDS:
                start, cpu = perf_counter(), process_time()
                w = LoadedVIE(side, band)
                target = target_cells(w.disk, spec)
                zcore = w.setup(target).z
                norm_core = np.linalg.norm((zcore - w.z0)[UPPER])
                for g in GRADES:
                    if g.name in SELECT:
                        z, info = solve_case(w, spec, g, target, False, seed=0)
                        state = w.setup(info["chi"], local_series(spec, band))
                        a = np.eye(len(state.ids)) - state.chi[:, None] * state.g
                        reciprocal_condition, reason = zgecon(state.lu[0], np.linalg.norm(a, 1))
                        if reason != 0:
                            raise ArithmeticError(f"zgecon info {reason}")
                        rows.append(dict(side=side, MHz=band, grade=g.name, active_cells=len(state.ids),
                                         rho_band=float(np.linalg.norm((z-zcore)[UPPER])/norm_core),
                                         target_norm_ohm=float(np.sqrt(2)*norm_core),
                                         estimate_current_matrix_cond_1=1/reciprocal_condition))
                        print(rows[-1], flush=True)
                rows[-1].update(wall_since_band_start_s=perf_counter()-start, cpu_since_band_start_s=process_time()-cpu)
                OUT.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    compute()
