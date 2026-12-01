"""Second-pass 3-chain geometry and energy comparison on the fixed transfer subset."""
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from gate1 import record, wave_error
import gate2_transfer as bridge
from loaded_vie import LoadedVIE, interface, offdiag, shell_cells
from measurement import acquire_runs, active_sources, load_protocol, predict, virtual_recover
from noise_propagation import thermal_rms_ohm

BASELINE = bridge.OUT
OUT = BASELINE.parent / "gate2_virtual_spread"
SPREAD = (0, 2, 5)
COLUMNS = (0, 1, 2)
DOSES = {"spread_equal": bridge.ENERGY, "spread_100x": 100*bridge.ENERGY}
REFERENCE = "grade2_calibrated"
DESIGN = bridge.design
LIMIT = .20


def make_data():
    start, cpu = perf_counter(), process_time()
    OUT.mkdir(exist_ok=True)
    a, _ = load_protocol(chains=SPREAD, anchor=True)
    tr = [v for v in a if not v.mode.endswith("held")]
    active = active_sources(tr, SPREAD)
    readings, calibration, ledger = {}, {}, {}
    with np.load(BASELINE/"scoring_arrays.npz") as labels:
        for entry in [k.removesuffix("_signal") for k in labels.files if k.endswith("_signal")]:
            i = int(labels[entry+"_specimen"])
            band = int(entry.split("_")[1])
            grade = next(g for g in DESIGN.GRADES if g.name == labels[entry+"_grade"])
            spec = DESIGN.specimen(i)
            w = LoadedVIE(32, band, hidden_positions=spec.positions[:grade.count])
            ref = LoadedVIE(32, band)
            target = DESIGN.target_cells(w.disk, spec)
            chi = target + shell_cells(w.disk, grade.thickness, grade.contrast, profile_seed=spec.shell_seed)
            state = w.setup(chi, DESIGN.local_series(spec, band, grade.count))
            hidden_load = DESIGN.hidden_load(spec,band,grade.count)
            # Pair physical residual draws with the earlier adjacent-chain generator.
            rng = np.random.default_rng(7037762+9001*i+band)
            def drift():
                return np.exp(rng.normal(0,DESIGN.GAIN_STD,8)
                              + 1j*rng.normal(0,DESIGN.PHASE_STD_RAD,8))
            tx, rx = drift(), drift()
            perturbed_tr = bridge.jitter(tr,rng)
            # Validation remains the sealed, common (0,1,2) observation.
            # Consume the prior holdout jitter and direct receiver RNG draws.
            _ = bridge.jitter([bridge.LoadAction("grade2_held","held",DESIGN.holdout_gamma(band))],rng)
            _ = rng.normal(size=(2,1,8,8))
            noise = (rng.normal(size=(len(tr),3,3))+1j*rng.normal(size=(len(tr),3,3)))*active[:,None,:]
            calibration[f"{band}_empty"] = ref.matched(ref.setup(np.zeros(ref.disk.n)))
            calibration[f"{band}_gamma"] = np.array([v.gamma for v in tr])
            calibration[f"{band}_active"] = active
            for tag,energy in DOSES.items():
                raw, logs, amp = acquire_runs(w, state, perturbed_tr, SPREAD, energy, hidden_load,
                    tx=tx[list(SPREAD)],independent_indices=(0,len(tr)-1),dwell_s=DESIGN.DWELL_S)
                obs = raw*rx[None,list(SPREAD),None]+DESIGN.IF_NOISE_SQRT_W*noise
                readings[f"{entry}_{tag}"] = obs
                calibration[f"{band}_{tag}_amp"] = amp
                ledger[f"{entry}_{tag}"] = dict(
                    min_dissipation_ohm=min(r["min_impedance_real_eig_ohm"] for r in logs),
                    independent_sqrtW=max(r.get("independent_block_wave_max_abs",0.) for r in logs),
                    reciprocity=max(r["antenna_reciprocity_rel"] for r in logs),
                    power_balance_W=max(r["power_balance_max_W"] for r in logs),
                    source_feedback_overlap_W=max(max(abs(np.asarray(r["source_feedback_overlap_W"]))) for r in logs),
                    max_active_load_norm=max(r["load_norm"] for r in logs),
                    max_per_shot_incident_power_W=max(max(r["incident_W"]) for r in logs),
                    load_states=len(logs), shots=sum(r["shots"] for r in logs),
                    dwell_s=sum(r["dwell_s"] for r in logs),
                    incident_J=sum(r["incident_J"] for r in logs))
    np.savez_compressed(OUT/"waves.npz",**readings)
    np.savez_compressed(OUT/"public_protocol.npz",**calibration)
    record(OUT/"acquisition.json", dict(
        model="linear time-harmonic VIE and unchanged receiver error laws; no amplifier or compression model",
        chains=SPREAD, doses_per_frequency_J=DOSES, ledger=ledger,
        thermal_sigma_per_component_sqrtW=DESIGN.IF_NOISE_SQRT_W,
        amplitude_sigma=DESIGN.GAIN_STD, phase_sigma_rad=DESIGN.PHASE_STD_RAD,
        load_gamma_sigma_per_component=DESIGN.LOAD_STD, wall_s=perf_counter()-start, cpu_s=process_time()-cpu))


def fit():
    start, cpu = perf_counter(), process_time()
    estimates, diagnostics = {}, {}
    nind = 36
    with (np.load(OUT/"waves.npz") as waves, np.load(OUT/"public_protocol.npz") as calibration):
        for key in waves.files:
            _, band, tag = key.split("_",2)
            gamma = calibration[f"{band}_gamma"]
            active = calibration[f"{band}_active"]
            s0 = calibration[f"{band}_empty"]
            amp = calibration[f"{band}_{tag}_amp"]
            y = waves[key]/amp
            init,_ = virtual_recover(y[:nind],gamma[:nind],s0,SPREAD)
            s, fitlog = virtual_recover(y,gamma,s0,SPREAD,warm=init,active=active)
            u = thermal_rms_ohm(s, DESIGN.IF_NOISE_SQRT_W, amp, gamma, active, SPREAD)
            estimates[key] = s
            diagnostics[key] = dict(sigma_ohm=u["rms_ohm"], min_jacobian_sv=u["min_jacobian_sv"],
                max_jacobian_sv=u["max_jacobian_sv"], solver_evaluations=fitlog["nfev"],
                solver_success=fitlog["success"], fit_residual_norm=fitlog["residual_norm"])
    np.savez_compressed(OUT/"fits.npz",**estimates)
    record(OUT/"online_fit.json", dict(rows=diagnostics,wall_s=perf_counter()-start,
                                     cpu_s=process_time()-cpu))


def score():
    start, cpu = perf_counter(), process_time()
    logs=json.loads((OUT/"online_fit.json").read_text())["rows"]
    adj_noise=json.loads((BASELINE/"thermal_covariance.json").read_text())["rows"]
    old=json.loads((BASELINE/"scores.json").read_text())["rows"]
    rows=[]
    with (np.load(OUT/"fits.npz") as fits, np.load(BASELINE/"waves.npz") as waves,
          np.load(BASELINE/"public_protocol.npz") as p):
        for row in old:
            record_row = {k:v for k,v in row.items() if k!="fits"}
            tag,band = row["id"],row["frequency_MHz"]
            z=interface(waves[f"{tag}_direct_ideal"][0]/p[f"{band}_direct_amp"])
            held=waves[f"{tag}_held_ideal"][0]
            reference= [v for v in row["fits"] if v["mode"]==REFERENCE]
            info={}
            for base in reference:
                name="adjacent_equal" if base["arm"]=="virtual" else "direct_equal"
                info[name]=dict(target_ratio=base["target_normalized_reconstruction"],
                     held_complex_rel=base["held_clean"]["relative_complex_L2"],
                     thermal_rms_ohm=adj_noise[f"{tag}_{REFERENCE}_{base['arm']}"]["rms_ohm"])
            for method in DOSES:
                s = fits[f"{tag}_{method}"]
                zhat=interface(s)
                yhat=predict(s,p[f"{band}_held_g"][0],COLUMNS)*p[f"{band}_held_amp"]
                info[method]=dict(
                    target_ratio=float(np.linalg.norm(offdiag(zhat-z))/row["target_norm_ohm"]),
                    held_complex_rel=wave_error(yhat,held)["relative_complex_L2"],
                    thermal_rms_ohm=logs[f"{tag}_{method}"]["sigma_ohm"],
                    S_max_singular=float(np.linalg.norm(s,2)))
            rows.append(dict(**record_row,assessments=info))
    summary={}
    for a in rows[0]["assessments"]:
        sample = [r["assessments"][a] for r in rows]
        groups={}
        for r,s in zip(rows,sample):
            groups.setdefault(r["id"].split("_")[0],[]).append(s["target_ratio"]<=LIMIT)
        summary[a]=dict(
            median_target_ratio=float(np.median([r["target_ratio"] for r in sample])),
            max_target_ratio=float(max(r["target_ratio"] for r in sample)),
            median_held_complex_rel=float(np.median([r["held_complex_rel"] for r in sample])),
            median_predicted_thermal_rms_ohm=float(np.median([r["thermal_rms_ohm"] for r in sample])),
            predicted_thermal_rms_range_ohm=[float(np.min([r["thermal_rms_ohm"] for r in sample])),
                                           float(np.max([r["thermal_rms_ohm"] for r in sample]))],
            median_offline_thermal_target_ratio=float(np.median([s["thermal_rms_ohm"]/r["target_norm_ohm"]
                                                                  for r,s in zip(rows,sample)])),
            passing_frequency_conditions=sum(r["target_ratio"]<=LIMIT for r in sample),
            passing_specimen_grade_settings_both_bands=sum(all(a) for a in groups.values()))
    record(OUT/"scores.json",dict(threshold_target_ratio=LIMIT, independent_specimens=2,settings=6,
        frequency_conditions=12,details=rows,summary=summary,
        common_held_chains=COLUMNS, wall_s=perf_counter()-start,cpu_s=process_time()-cpu))


if __name__=="__main__":
    with threadpool_limits(1):
        make_data()
        fit()
        score()
