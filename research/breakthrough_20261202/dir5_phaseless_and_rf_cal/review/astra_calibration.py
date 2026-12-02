"""Isolated engineering sensitivity. Distributed drift and shunt tolerances were not fitted."""
import os
from pathlib import Path
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import solve, solve_sylvester

from astra_independent import HERE, arrays, parallel, spectral_inverse, write_csv, write_json, rel, relative_norm


def run():
    start,cpu = perf_counter(),process_time()
    rows=[]
    for file in sorted((HERE/"rf_inputs/offline").glob("*.npz")):
        data=arrays(file)
        z=data["antenna"]
        material=z-data["z_air"]
        identity=np.eye(len(z))
        for resistance in (15,50):
            g=1/resistance
            t=solve(identity+g*z,identity)
            inv_t=identity+g*z
            f=parallel(z,g)
            clean_h=z-f
            lower=1-np.linalg.norm(t,2)**2
            for nuisance in ("loaded_state_series_plus_0p1_ohm_each_port","switch_conductance_plus_1_percent"):
                if nuisance.startswith("loaded"):
                    delta_h=-.1*identity
                    delta_h_lin=delta_h
                else:
                    delta_h=f-parallel(z,1.01*g)
                    delta_h_lin=.01*g*(f@f)
                lin=solve_sylvester(inv_t,-t,inv_t@delta_h_lin)
                changed,_,_=spectral_inverse(clean_h+delta_h,g)
                actual=changed-z
                rows.append(dict(case=file.stem, resistance_ohm=resistance, perturbation=nuisance,
                                 delta_z_relative_to_true=float(np.linalg.norm(actual)/np.linalg.norm(z)),
                                 delta_z_over_material=relative_norm(actual,material),
                                 finite_gain_dZ_per_dH=relative_norm(actual,delta_h),
                                 linear_gain_upper=float(1/lower), linearization_error_rel=rel(lin,actual),
                                 state_side="both powers waves noiseless; only loaded state is changed"))
    write_csv(HERE/"review/astra_rf_calibration.csv",rows)
    summary=[]
    for resistance in (15,50):
        for nuisance in (rows[0]["perturbation"],rows[1]["perturbation"]):
            selected=[r for r in rows if r["resistance_ohm"]==resistance and r["perturbation"]==nuisance]
            summary.append(dict(resistance_ohm=resistance,perturbation=nuisance,cases=len(selected),
                                median_error_over_material=float(np.median([r["delta_z_over_material"] for r in selected])),
                                max_error_over_material=float(max(r["delta_z_over_material"] for r in selected)),
                                max_relative_linearization_error=float(max(r["linearization_error_rel"] for r in selected))))
    write_json(HERE/"review/ASTRA_CALIBRATION_AUDIT.json",
               dict(conditions=len(rows),grouping="descriptive median over 12 materials and 3 paired arrays",
                    exact_conditions="0.1 ohm common series increase OR 1% common conductance increase in loaded shot",
                    summaries=summary,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu))
    for row in summary:
        print(row)


if __name__=="__main__":
    run()
