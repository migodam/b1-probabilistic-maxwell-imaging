"""Identify visits to the frozen material gate within each independently restarted path."""
from pathlib import Path
import csv

from solver import HERE, ARMS
from run_study import LONG_STEPS
from score_study import GATE
from inputs_model import LEGACY, CLEAN

import numpy as np


def main():
    result = HERE / "results"
    rows, first_stage_rows = [], []
    with np.load(result / "long_trajectories.npz", allow_pickle=False) as data:
        for case in (LEGACY, CLEAN):
            for length in LONG_STEPS:
                for arm in ARMS:
                    prefix = f"{case}__{arm}__zero__{length}"
                    a = data[prefix+"__material_metrics"]
                    trace = data[prefix+"__steps"]
                    passes = np.flatnonzero((a[:,0]<=GATE["relative_L2_max"]) &
                                            (a[:,1]<=GATE["interior_L2_max"]) &
                                            (a[:,2]>=GATE["IoU_min"]))
                    terminal = len(a)-1
                    first = int(passes[0]) if len(passes) else None
                    last = int(passes[-1]) if len(passes) else None
                    offline_best = int(np.argmin(a[:,0]))
                    if arm == "soft":
                        i = int(np.argmin(a[1:length+1,0])) + 1
                        first_stage_rows.append({
                            "case":case,"steps_per_stage":length,
                            "same_beta_current_material_first_stage":bool(
                                np.array_equal(trace[:length,1],trace[:length,3])
                                and np.ptp(trace[:length,1])==0.),
                            "offline_lowest_L2_update":i,"lowest_L2":float(a[i,0]),
                            "associated_AO_energy":float(trace[i-1,7]),
                            "stage_end_L2":float(a[length,0]),
                            "stage_end_AO_energy":float(trace[length-1,7]),
                            "energy_increases_over_1e-12":int(np.count_nonzero(
                                np.diff(trace[:length,7])>1e-12)),
                        })
                    rows.append({
                        "case":case,"arm":arm,"steps_per_stage":length,
                        "ever_passed_joint_gate":bool(len(passes)),
                        "updates_passing_joint_gate":len(passes),"first_passing_update":first,
                        "last_passing_update":last,
                        "terminal_pass":last==terminal, "terminal_update":terminal,
                        "offline_lowest_L2":float(a[offline_best,0]),
                        "offline_lowest_L2_update":offline_best,
                        "terminal_L2_float32_path":float(a[-1,0]),
                        "max_material_increment_after_50":float(np.max(trace[50:,6],initial=0.)),
                        "median_late_material_increment":float(np.median(trace[-250:,6])),
                        "predictors_accepted":int(np.sum(trace[:,10])),
                        "max_parameter_increment":float(np.max(np.diff(trace[:,0]),initial=0.)),
                    })
    with (result/"long_drift_witness.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (result/"first_stage_witness.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(first_stage_rows[0]))
        w.writeheader()
        w.writerows(first_stage_rows)


if __name__=="__main__":
    main()
