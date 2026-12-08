"""Replay principal-phase behavior along paid strong-TM candidate sequences."""

import campaign as run
import numpy as np


STABLE_OBS_SIGMA = 8.
STABLE_PRED_SIGMA = 3.
STABLE_PRED_FRACTION = .05
METHODS = ("dbim", "dual", "takagi", "takagi_control")


def describe(out, modules):
    entries = []
    mod = modules[0]
    train, oracle = run.tm_packet(mod, "strong", out)
    for index in range(5):
        measured = train["raw_target_fit"][index]
        _, block, _, _, _ = run.tm_rig(modules, train, oracle, index)
        measured = measured - block.absolute_background
        pair = np.triu_indices(len(measured))
        observations = (.5 * (measured + measured.T))[pair]
        sigma = float(train["raw_sigma"])
        good = abs(observations) >= STABLE_OBS_SIGMA * sigma
        for method in METHODS:
            name = run.tm.stem(train, index, "oracle", method)
            path = out / "tm" / "online" / "strong" / f"{name}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as source:
                samples = source["trace_material"]
                wall = source["trace_seconds"]
                endpoint_prediction = source["train_wave"]
            predicted = np.stack([block.forward(chi)[pair] for chi in samples])
            closure = (endpoint_prediction - block.absolute_background)[pair]
            difference = float(np.linalg.norm(closure-predicted[-1]) /
                               max(np.linalg.norm(closure), 1e-30))
            if difference > 2e-10:
                raise ArithmeticError(f"Phase replay changed the paid endpoint for {name}: {difference:g}")
            phase = np.angle(predicted * observations.conj())
            valid = good & (abs(predicted) >= np.maximum(STABLE_PRED_SIGMA*sigma,
                                                         STABLE_PRED_FRACTION*abs(observations)))
            consecutive = valid[1:] & valid[:-1]
            crosses_cut = consecutive & (abs(np.diff(phase, axis=0)) > np.pi)
            backwards = valid & (abs(phase) > np.pi / 2.)
            stats = {
                "mother": str(train["material_ids"][index]), "method": method,
                "snapshots": len(predicted), "observed_high_snr_pairs": int(good.sum()),
                "consecutive_valid_pairs": int(consecutive.sum()),
                "principal_cut_crossings": int(crosses_cut.sum()),
                "final_valid_phase_pairs": int(valid[-1].sum()), "final_backward_pairs": int(backwards[-1].sum()),
                "final_phase_median_abs_rad": float(np.median(abs(phase[-1][valid[-1]]))) if valid[-1].any() else None,
                "endpoint_closure": difference,
            }
            entries.append(stats)
            run.write_arrays(out / "phase_audit" / path.name, predicted_increment=predicted,
                             observed_increment=observations, times=wall, phase=phase,
                             valid=valid, backwards=backwards, crosses_cut=crosses_cut)
    if entries:
        run.write_json(out / "phase_audit" / "strong_tm_phase.json", entries)
    return entries
