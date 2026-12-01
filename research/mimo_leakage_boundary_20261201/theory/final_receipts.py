"""Independent original-circuit replay of the final candidates on all 56 calibrated loads."""
import csv
import json
from time import perf_counter, process_time

import numpy as np
from scipy.stats import chi2, norm as gaussian
from threadpoolctl import threadpool_limits

from joint_refit import BANDS, GRADES, HERE, PORTS, WAVE_AMPLITUDE, LoadedVIE, specimen
from diagnostic.design import IF_NOISE_SQRT_W
from measurement import CHAINS, active_sources, exposed_gamma, load_protocol


def run():
    target = HERE / "verification"
    target.mkdir(exist_ok=True)
    obj = specimen(0)
    actions = load_protocol(anchor=True)[0]
    active = active_sources(actions)
    old = [a.name for a in load_protocol()[0]]
    names = [a.name for a in actions]
    mask = [names.index(i) for i in old]
    bounds = {r["grade"]:r for r in json.loads((HERE/"conditional_bounds.json").read_text())["rows"]}
    summaries = []
    clock, cpu = perf_counter(), process_time()
    for grade in GRADES:
        path = HERE / "refits" / grade.name
        data = json.loads((path.parent/(path.name+".json")).read_text())
        if "polish_passes" not in data:
            raise RuntimeError(f"Still awaiting polish for {grade.name}")
        waves = [LoadedVIE(32,f,8,obj.positions[:grade.count]) for f in BANDS]
        arrays = {}
        report = {}
        with np.load(path.parent/(path.name+".npz")) as archive:
            for label in ("raw","reaction"):
                measured = np.zeros((2, 2, len(actions), 3, 3), complex)
                er = 0.
                upper, gains = [], []
                for ib, (freq, w) in enumerate(zip(BANDS, waves)):
                    mats = []
                    for side in range(2):
                        prefix = f"{label}_side{side}_f{freq}"
                        st = w.setup(archive[prefix+"_cells"], archive[prefix+"_series"])
                        zload = archive[prefix+"_hidden_z"]
                        g = np.diag((zload-50.)/(zload+50.))
                        drive = WAVE_AMPLITUDE * np.eye(w.size)[:,CHAINS]
                        for ii, action in enumerate(actions):
                            selected = active[ii]
                            u = w.acquire(st, exposed_gamma(action.gamma,w.size,g),
                                          drive[:,selected], audit=False)
                            measured[side,ib,ii][:,selected] = u[list(CHAINS)]
                        er = max(er, np.max(abs(measured[side,ib,mask] - archive[prefix+"_extra"])))
                        mats.append(archive[prefix+"_matched"] / WAVE_AMPLITUDE)
                    gp, gm = (np.linalg.norm(s,2) for s in mats)
                    gains.append([gp,gm])
                    upper.append(np.linalg.norm(mats[0]-mats[1],2) / ((1-gp)*(1-gm))
                                 if max(gp,gm) < 1 else None)
                arrays[label] = measured
                diff = measured[0]-measured[1]
                report[label] = dict(
                    max_single_load_F_sqrt_W=float(np.linalg.norm(diff,axis=(-2,-1)).max()),
                    all56_F_sqrt_W=float(np.linalg.norm(diff)),
                    baseline_52_direct_replay_max_discrepancy_sqrt_W=float(er),
                    arbitrary_passive_load_unit_gain_upper_two_bands=upper,
                    matched_scattering_spectral_gains=gains)
        row = dict(grade=grade.name, shell_cells_each=data["n_shell_each"],
                   free_each=data["free_real_coords_each"], raw_initial=data["before"]["raw"],
                   z_initial=data["before"]["reaction"], raw_best=data["best"]["raw"]["raw_norm_sqrt_W"],
                   z_on_raw_best=data["best"]["raw"]["reaction_norm_ohm"],
                   raw_on_z_best=data["best"]["reaction"]["raw_norm_sqrt_W"],
                   z_best=data["best"]["reaction"]["reaction_norm_ohm"],
                   raw_best_over_clean=data["best"]["raw"]["relative_raw"],
                   z_best_over_clean=data["best"]["reaction"]["relative_reaction"],
                   q_lower_over_clean=bounds[grade.name]["projected_pair_lower_over_clean"],
                   matched_raw_lower=bounds[grade.name]["matched_raw_pair_lower_sqrt_W"],
                   extra56_max_on_raw_best=report["raw"]["max_single_load_F_sqrt_W"],
                   all_passive_gain_upper_400=report["raw"]["arbitrary_passive_load_unit_gain_upper_two_bands"][0],
                   all_passive_gain_upper_460=report["raw"]["arbitrary_passive_load_unit_gain_upper_two_bands"][1],
                   total_pair_evaluations=data["total_joint_state_evaluations"],
                   search_wall_s=data["total_wall_s"], search_cpu_s=data["total_cpu_s"])
        row["known_nominal_pair_distance_in_real_IF_sigma"] = row["raw_best"]/IF_NOISE_SQRT_W
        row["equal_prior_error_if_only_independent_IF_noise"] = float(
            gaussian.cdf(-.5 * row["known_nominal_pair_distance_in_real_IF_sigma"]))
        summaries.append(row)
        np.savez_compressed(target/(grade.name+".npz"), **arrays)
        (target/(grade.name+".json")).write_text(json.dumps(report, indent=2)+"\n")
    with (HERE/"attack_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    index = dict(frequencies_MHz=BANDS,physical_load_count=len(names),load_names=names,
                 active_source_mask=active.tolist(), source_links_per_band=int(active.sum()),
                 available_incident_power_per_shot_W=float(WAVE_AMPLITUDE**2),
                 matched_8_and_loaded_3_two_band_complex_entries=2*(8**2+3**2),
                 sigma_per_real_component_IF_sqrt_W=IF_NOISE_SQRT_W,
                 IF_only_single_record_95_percent_ball_sqrt_W=float(
                     IF_NOISE_SQRT_W*np.sqrt(chi2.ppf(.95,2*2*(8**2+3**2)))),
                 warning="The IF-only 95% quantile is not a deterministic hardware radius. "
                         "Receiver gain/phase and load calibration are structured and shared.",
                 replay_wall_s=perf_counter()-clock,replay_process_cpu_s=process_time()-cpu)
    (target/"index.json").write_text(json.dumps(index,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(1):
        run()
