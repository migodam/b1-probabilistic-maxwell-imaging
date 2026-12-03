"""Restore numeric scores from the validated wave arrays after an output failure."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import replay_learning_residuals as s
import numpy as np

HERE = Path(__file__).resolve().parent
PACKETS = HERE/"learning_residual_arrays"


def restore(idx):
    a = s.ARCHIVE
    obs, object_id, condition, grid, family = [str(a[key][idx]) for key in
        ("observation_id","object_id","condition","discretization","family")]
    if grid != "matched":
        # Only these eight require a second solve to restore optimizer statuses.
        return s.replay(idx)[0]
    old = s.EXISTING[obs]
    with np.load(PACKETS/f"{obs}.npz",allow_pickle=False) as packet:
        arrays={k:packet[k] for k in packet.files}
    checks={}
    l2 = list(a["method_names"]).index("L2_Native_5Plus1_Input")
    for key,tag in (("x0","x0"),("x30","refined"),("material_reference","truth")):
        archived = a[tag][idx] if tag=="truth" else a[tag][idx,l2]
        s.assert_agreement(arrays[key],archived.ravel(),checks,key)
    row={}
    for direction in ("fit","held"):
        clean,noisy,pred_t,pred_b,pred_e,w0,w30,ideal_acq,ideal_coarse = arrays[direction+"_reference_waves"]
        comps = arrays[direction+"_residual_components"]
        s.assert_agreement(clean,a[f"raw_target_{direction}_noise_free"][idx],checks,direction+"_clean")
        s.assert_agreement(noisy,a[f"raw_target_{direction}"][idx],checks,direction+"_noisy")
        s.assert_agreement(w0,a[f"raw_prediction_{direction}"][idx,l2,0],checks,direction+"_x0")
        s.assert_agreement(w30,a[f"raw_prediction_{direction}"][idx,l2,1],checks,direction+"_x30")
        for k,wave in enumerate((w0,w30),4):
            s.assert_agreement(sum(comps[:4])+comps[k],wave-noisy,checks,direction+f"_closure{k}",tol=1e-12)
        row[direction] = dict(
            component_rms={k:s.format_norm(v) for k,v in zip(s.NAMES,comps)},
            ideal_instrument_grid_discrepancy=s.format_norm(ideal_coarse-ideal_acq),
            ideal_instrument_with_paired_noise=s.format_norm(ideal_coarse-ideal_acq-(noisy-clean)),
            target_time_exact_reference_noisy=s.format_norm(pred_t-noisy),
            shared_exact_reference_noisy=s.format_norm(pred_b-noisy),
            estimated_reference_noisy=s.format_norm(pred_e-noisy),
            network_noisy=s.format_norm(w0-noisy),after_30_noisy=s.format_norm(w30-noisy),
        )
        if len(comps)==7:
            final = pred_e+comps[6]
            val = s.format_norm(final-noisy)
            row[direction]["after_120_noisy"] = val
            s.assert_agreement(val,old["refined120"][f"{direction}_sigma"],checks,direction+"_120",tol=1e-7)
        wave_key = direction+"_clean_known_map_120_wave"
        if wave_key in arrays:
            wave = arrays[wave_key]
            val = s.format_norm(wave-clean)
            row[direction]["clean_known_map_120"] = val
            row[direction]["noisy_score_clean_known_map_120"] = s.format_norm(wave-noisy)
            s.assert_agreement(val,old["noisefree_truecal_control"][f"step120_{direction}_clean_sigma"],
                               checks,direction+"_known120",tol=1e-7)
        host_key = direction+"_known_map_background_components"
        if host_key in arrays:
            row[direction]["background_mismatch"] = {str(p):s.format_norm(v) for p,v in
                zip((1,5,10),arrays[host_key],strict=True)}
    if old["nullspace_analysis"]:
        row["local_sensitivity"] = dict(
            fit_numerical_rank=72,fit_null_dim=328,
            held_frobenius_null_ratio=old["nullspace_analysis"]["J_held_fro_frac_exact_null"],
        )
    row.update(observation=obs,object=object_id,family=family,condition=condition,discretization=grid,
               replay_max_differences=checks,archive_index=int(idx),restored_from_checked_wave_arrays=True)
    return row


def main():
    start=perf_counter()
    with np.load(s.W3/"ood_reconstructions.npz",allow_pickle=False) as archive:
        indices=np.flatnonzero(archive["split"]=="ood_test")
    with ProcessPoolExecutor(max_workers=2,initializer=s.init_worker) as pool:
        rows=list(pool.map(restore,indices))
    for row in rows:
        assert (PACKETS/f"{row['observation']}.npz").is_file()
    report=dict(rows=rows,summary=s.summary(rows),stage_names=list(s.NAMES),
                fit_noise_scale=float(s.FIT_LEVEL),held_noise_scale=float(s.HELD_LEVEL),sigma=s.SIGMA,
                wall_seconds=perf_counter()-start,recovered_after_original_wave_replay=True)
    (HERE/"ws3_learning_residual_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Recovered {len(rows)} observation records and all rebuilt cross-grid optimization summaries.",flush=True)


if __name__ == "__main__":
    main()
