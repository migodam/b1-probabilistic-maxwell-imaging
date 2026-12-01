"""Paired acquisition with residual complex launch/receiver calibration errors."""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gate1 import OUT, record, wave_error
from loaded_vie import LoadedVIE, interface, offdiag
from measurement import (CHAINS, DWELL_S, LoadAction, acquire_runs, active_sources,
                         load_protocol, predict, virtual_recover)

# Standard deviations are per real amplitude and per phase coordinate.
LEVELS = ((2e-5, .002), (2e-4, .02))
THERMAL = (2e-7, 2e-6)


def calibration_factors(tokens, amplitude_std, phase_std_deg):
    amp, phase = tokens
    return (1 + amplitude_std*amp) * np.exp(1j*np.deg2rad(phase_std_deg)*phase)


def paired_acquisition():
    rng = np.random.default_rng(525890)
    w = LoadedVIE()
    s0 = w.matched(w.setup(np.zeros(w.side**2)))
    direct = [LoadAction("matched", "direct", np.zeros_like(s0))]
    actions, _ = load_protocol(anchor=True)
    ta = [a for a in actions if not a.mode.endswith("held")]
    ha = [a for a in actions if a.mode.endswith("held")]
    n, mask_h = active_sources(ta), active_sources(ha)
    ledger, reads, offline = {}, {}, {}
    with np.load(OUT/"scoring_truth.npz") as oracle:
        tags = [key.removesuffix("_chi") for key in oracle.files if key.endswith("_chi")]
        for tag in tags:
            state = w.setup(oracle[tag+"_chi"], oracle[tag+"_series"])
            record_items = []
            for level, (amplitude_std, phase_std) in enumerate(LEVELS):
                tx = calibration_factors(rng.normal(size=(2,w.size)), amplitude_std, phase_std)
                rx = calibration_factors(rng.normal(size=(2,w.size)), amplitude_std, phase_std)
                ledger_piece = {}
                for arm, sets, chains in [("direct",direct,tuple(range(w.size))),
                                          ("train",ta,CHAINS), ("held",ha,CHAINS)]:
                    wave, log, amp = acquire_runs(w,state,sets,chains,tx=tx[list(chains)],
                                                  independent_indices=(0,))
                    observed = wave * rx[None, list(chains), None]
                    mask = active_sources(sets,chains)[:,None,:]
                    error = THERMAL[level]*(rng.normal(size=wave.shape)+1j*rng.normal(size=wave.shape))*mask
                    key = f"{tag}_k{level}_{arm}"
                    reads[key + "_calibration_only"] = observed
                    reads[key + "_combined"] = observed + error
                    offline[key + "_tx"] = tx
                    offline[key + "_rx"] = rx
                    ledger_piece[arm] = dict(incident_energy_J=sum(a["incident_J"] for a in log),
                                            receiver_gain_rms=float(np.linalg.norm(rx-1)/np.sqrt(len(rx))),
                                            max_source_overlap_W=float(max(max(abs(np.asarray(a["source_feedback_overlap_W"]))) for a in log)),
                                            worst_power_balance_W=max(a["power_balance_max_W"] for a in log),
                                            max_independent_solver_error_sqrtW=max(a.get("independent_block_wave_max_abs",0) for a in log),
                                            shots=int(sum(a["shots"] for a in log)),
                                            dwell_s=sum(a["dwell_s"] for a in log),
                                            nominal_amp_sqrtW=amp)
                record_items.append(ledger_piece)
            ledger[tag] = record_items
    np.savez_compressed(OUT/"calibration_blind_reads.npz",**reads)
    np.savez_compressed(OUT/"calibration_offline_factors.npz",**offline)
    record(OUT/"calibration_ledger.json",dict(conditions=ledger, levels=LEVELS,
          gaussian_thermal_component_std_sqrtW=THERMAL,
          drift_contract="unknown per-chain complex launch and receiver gains, independent across chain and direction; stable over paired load states, with exact arm aggregate launched-energy control"))


def fit_and_score():
    actions, _ = load_protocol(anchor=True)
    ta = [a for a in actions if not a.mode.endswith("held")]
    ha = [a for a in actions if a.mode.endswith("held")]
    n, mh = active_sources(ta), active_sources(ha)
    with (np.load(OUT/"public_protocol.npz") as public,
          np.load(OUT/"calibration_blind_reads.npz") as data):
        s0 = public["s_empty"]
        fits = {}
        for key in [k for k in data.files if "_train_" in k]:
            tag, mode = key.split("_train_")
            normalized = data[key]/public["amp_virtual"]
            diag, _ = virtual_recover(normalized[:36], [a.gamma for a in ta][:36], s0)
            virtual, _ = virtual_recover(normalized,[a.gamma for a in ta],s0,warm=diag,active=n)
            d0 = data[f"{tag}_direct_{mode}"][0]/public["amp_direct"]
            fits[tag+"_"+mode+"_direct"] = .5*(d0+d0.T)
            fits[tag+"_"+mode+"_virtual"] = virtual
        np.savez_compressed(OUT/"calibration_fits.npz",**fits)
    rows = []
    with (np.load(OUT/"public_protocol.npz") as public, np.load(OUT/"scoring_truth.npz") as oracle,
          np.load(OUT/"calibration_blind_reads.npz") as data):
        for key, s in fits.items():
            tag, setting = key[:8], key[9:]
            mode,arm = setting[3:].rsplit("_",1)
            held_raw = data[f"{tag}_{setting[:2]}_held_{mode}"]
            z = interface(s)
            true_z = interface(oracle[tag+"_s"])
            target_norm = np.linalg.norm(offdiag(true_z-public["z_empty"]))
            held = np.array([predict(s,a.gamma,active=m) for a,m in zip(ha,mh)])*public["amp_held"]
            H = lambda x: x.transpose(0,2,1)[mh]
            rows.append(dict(tag=tag, level=int(setting[1]), mode=mode,arm=arm,
               error_over_target=float(np.linalg.norm(offdiag(z-true_z))/target_norm),
               held_clean=wave_error(H(held),H(oracle[tag+"_held_clean"])),
               held_measured=wave_error(H(held),H(held_raw)),
               s_max_singular=float(np.linalg.norm(s,2)),
               z_min_dissipation_ohm=float(np.linalg.eigvalsh((z+z.conj().T)/2)[0])))
    pooled = []
    for i, (a,p) in enumerate(LEVELS):
        for mode in ("calibration_only","combined"):
            for arm in ("direct","virtual"):
                r=[k for k in rows if (k["level"],k["mode"],k["arm"])==(i,mode,arm)]
                pooled.append(dict(level=i,amplitude_std=a,phase_std_deg=p,mode=mode,arm=arm,
                    median_target_error_ratio=float(np.median([k["error_over_target"] for k in r])),
                    max_target_error_ratio=float(max(k["error_over_target"] for k in r)),
                    median_held_complex_relative=float(np.median([k["held_clean"]["relative_complex_L2"] for k in r]))))
    record(OUT/"calibration_scores.json",dict(pooled=pooled,rows=rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        paired_acquisition()
        fit_and_score()
