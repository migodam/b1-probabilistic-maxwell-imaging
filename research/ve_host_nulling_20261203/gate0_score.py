"""Design train-only beams, then score with sealed paired evidence."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr, ndtri

OUT = Path(__file__).resolve().parent
RANKS = (1, 3)
SCALES = (.85, 1.15, .70, 1.30)
POSITIVE = (
    "strong_weak__full", "strong_weak__half", "closed_shell__full", "closed_shell__half",
    "surrounded_columns__full", "ld26_shell_A_5f", "ld26_shell_B_high_5f",
)


def negative_id(obs_id):
    token = "__" if "__" in obs_id else "_5f"
    return obs_id.replace(token, f"_null{token}")


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file}


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def power(matrix):
    return float(np.vdot(matrix, matrix).real)


def gram(matrix):
    return matrix.conj().swapaxes(-1, -2) @ matrix


def per_band(values, length):
    return np.broadcast_to(values, (length, values.shape[-1]))


def field_grams(fields, weights):
    weights = per_band(weights, len(fields))
    mass = weights.sum(axis=1)
    if np.any(mass <= 0):
        raise ValueError("Empty host/ROI cannot define a generalized Rayleigh problem")
    return gram(fields * np.sqrt(weights / mass[:, None])[:, :, None])


def beams(fields, host, roi):
    host_grams, roi_grams = field_grams(fields, host), field_grams(fields, roi)
    ident = np.eye(fields.shape[-1])
    spectra, hosts, vectors, ridges = [], [], [], []
    for h, w in zip(host_grams, roi_grams, strict=True):
        ridge = .01 * np.trace(h).real / len(h)
        if ridge <= 0:
            raise ValueError("Zero host energy")
        spectrum, vec = eigh(w, h + ridge * ident)
        basis, _ = np.linalg.qr(vec[:, -max(RANKS):][:, ::-1], mode="reduced")
        spectra.append(spectrum[::-1])
        hosts.append(np.maximum(0., eigh(h, eigvals_only=True)[::-1]))
        ridges.append(ridge)
        vectors.append(basis)
    return np.asarray(vectors), np.asarray(spectra), np.asarray(hosts), np.asarray(ridges)


def design(path, destination):
    # No offline scores, acquisition truth, held-out channels or paired record.
    with np.load(path, allow_pickle=False) as online:
        valid = bool(online["fit_valid"])
        u = online["blind_u_train"]
        host = online["blind_host_weight"]
        roi = online["blind_roi_weight"]
        y = online["Y_train"]
        host_pred = online["K_host_train"]
    if u.shape[0] != y.shape[0] or u.shape[-1] != y.shape[-1] or y.shape != host_pred.shape:
        raise ValueError(f"Mismatch among online field, data and original-port prediction: {path}")
    start_wall, start_cpu = perf_counter(), process_time()
    has_beam = bool(np.all(per_band(host, len(u)).sum(axis=1) > 0) and
                    np.all(per_band(roi, len(u)).sum(axis=1) > 0))
    if has_beam:
        q, spec, hp, mu = beams(u, host, roi)
        np.testing.assert_allclose(gram(q), np.broadcast_to(np.eye(q.shape[-1]), gram(q).shape),
                                   rtol=0., atol=1e-12)
        beam_wall, beam_cpu = perf_counter() - start_wall, process_time() - start_cpu
        np.savez_compressed(destination, A=q, eigenvalues=spec, host_eigenvalues=hp, mu=mu,
                            fit_valid=valid, K_virtual=y @ q, K_host_virtual=host_pred @ q,
                            residual_virtual=(y - host_pred) @ q)
    else:
        beam_wall, beam_cpu = 0., 0.
        np.savez_compressed(destination, fit_valid=False)
    return {"beam_wall_s": beam_wall, "beam_cpu_s": beam_cpu, "host_fit_valid": valid}


def training(raw, key):
    return raw[key][:, raw["train_rx"]][:, :, raw["train_tx"]]


def spectrum_summary(spectrum, host_spectrum, mu):
    rows = []
    for eig, h, m in zip(spectrum, host_spectrum, mu, strict=True):
        rows.append(dict(generalized_eigenvalues=eig.tolist(), host_eigenvalues=h.tolist(),
                         host_at_least_tenth_singular=int(np.sum(h >= .01 * h[0])),
                         host_participation_rank=float(h.sum() ** 2 / np.sum(h ** 2)),
                         host_min_to_max_power=float(h[-1] / h[0]), mu=float(m)))
    return rows


def signal_parts(signal, leak, basis, sigma):
    width = basis.shape[-1]
    noise = signal.shape[1] * np.sum(sigma ** 2)
    p_sig = power(signal @ basis) / width
    p_leak = power(leak @ basis) / width
    return {"signal_power_per_source": p_sig, "interference_power_per_source": p_leak,
            "noise_power_per_source": float(noise), "sinr": p_sig / (p_leak + noise)}


def sinr_comparison(signal, leak, basis, sigma):
    nominal = signal_parts(signal, leak, basis, sigma)
    ident = np.broadcast_to(np.eye(signal.shape[-1]), (len(signal), signal.shape[-1], signal.shape[-1]))
    ordinary = signal_parts(signal, leak, ident, sigma)
    per_column_signal = np.sum(abs(signal) ** 2, axis=(0, 1))
    per_column_leak = np.sum(abs(leak) ** 2, axis=(0, 1))
    per_column = per_column_signal / (per_column_leak + ordinary["noise_power_per_source"])
    return dict(**nominal, gain=nominal["sinr"] / ordinary["sinr"],
                single_sinr=ordinary["sinr"], single_mean_of_column_ratios=float(per_column.mean()),
                best_fixed_physical_column_sinr=float(per_column.max()),
                single_interference_power_per_source=ordinary["interference_power_per_source"])


def port_bound(signal, leak, sigma, rank):
    """Maximum receiver SINR with the exact signature/leakage and equal band weights."""
    p = gram(signal)
    d = gram(leak) + (signal.shape[1] * sigma ** 2)[:, None, None] * np.eye(signal.shape[-1])
    unrestricted = max(eigh(x, z, eigvals_only=True)[-1] for x, z in zip(p, d, strict=True))
    left, right = 0., max(unrestricted, np.finfo(float).eps)
    for _ in range(39):
        trial = (left + right) / 2
        support = sum(np.linalg.eigvalsh(kernel)[-rank:].sum() for kernel in p - trial * d)
        if support > 0:
            left = trial
        else:
            right = trial
    return float((left + right) / 2)


def focus(fields, host_weight, weak_weight, basis):
    projected = fields @ basis
    gain = {}
    for region, weight in (("host", host_weight), ("weak", weak_weight)):
        weights = per_band(weight, len(fields))
        area = weights.sum(axis=1)
        p_full = np.sum(weights[:, :, None] * abs(fields) ** 2, axis=(1, 2)) / (fields.shape[-1] * area)
        p_beam = np.sum(weights[:, :, None] * abs(projected) ** 2, axis=(1, 2)) / (basis.shape[-1] * area)
        gain[f"{region}_mean_power_single"] = float(p_full.mean())
        gain[f"{region}_mean_power_virtual"] = float(p_beam.mean())
        gain[f"{region}_gain"] = float(p_beam.mean() / p_full.mean())
        gain[f"{region}_gain_by_frequency"] = (p_beam / p_full).tolist()
    gain["rho_focus"] = gain["weak_gain"] / gain["host_gain"]
    return gain


def detection(delta, host_leak, paired_difference, minus_residual, sigma, basis):
    whiten = sigma[:, None, None]
    template = (delta @ basis) / whiten
    observed = (paired_difference @ basis) / whiten
    negative = (minus_residual @ basis) / whiten
    nuisance = (host_leak @ basis) / whiten
    signal = power(template)
    dprime = np.sqrt(2 * signal)
    z_null_shift = np.sqrt(2 / signal) * np.vdot(template, nuisance).real
    z_neg_actual = np.sqrt(2 / signal) * np.vdot(template, negative).real
    z_pair = np.sqrt(2 / signal) * np.vdot(template, observed).real
    z95 = ndtri(.95)
    return dict(dprime_known_signature=float(dprime),
                matched_test_power_at_5pct=float(ndtr(dprime - z95)),
                omnibus_energy_shift_sd=float(signal / np.sqrt(template.size)),
                paired_shared_noise_matched_score=float(z_pair),
                paired_difference_matches_clean_relative=float(np.sqrt(power(observed - template) / signal)),
                nominal_mismatch_null_mean_shift_sd=float(z_null_shift),
                nominal_mismatch_template_false_alarm=float(ndtr(z_null_shift - z95)),
                archived_negative_signed_score=float(z_neg_actual),
                archived_negative_equivalent_template_fraction=float(z_neg_actual / dprime))


def audit(raw, negative):
    tx, rx = raw["train_tx"], raw["train_rx"]
    held_tx, held_rx = raw["held_tx"], raw["held_rx"]
    target = raw["host_port" if negative else "positive_port"]
    audited = {}
    for key in ("fit_unmasked_port", "blind_port"):
        if key not in raw:
            continue
        p = raw[key]
        ds = {
            "train_noisy": (p[:, rx][:, :, tx], raw["Y"][:, rx][:, :, tx]),
            "train_clean": (p[:, rx][:, :, tx], target[:, rx][:, :, tx]),
            "held_sources_all_receivers_clean": (p[:, :, held_tx], target[:, :, held_tx]),
            "held_receivers_train_sources_clean": (p[:, held_rx][:, :, tx], target[:, held_rx][:, :, tx]),
        }
        audited[key] = {name: float(np.sqrt(power(p1 - p2) / power(p2)))
                        for name, (p1, p2) in ds.items()}
    return audited


def analyze_obs(raw, positive, negative, online, obs_negative):
    sigma = np.broadcast_to(raw["sigma"], (len(raw["Y"]),))
    u_true = raw["oracle_u" if obs_negative else "true_u"][:, :, raw["train_tx"]]
    orc_field = raw["oracle_u"][:, :, raw["train_tx"]]
    start = perf_counter()
    oracle, ospec, host_spectrum, mu = beams(orc_field, raw["host_weight"], raw["weak_weight"])
    oracle_wall = perf_counter() - start
    delta = training(raw, "positive_port") - training(raw, "host_port")
    data_difference = training(positive, "Y") - training(negative, "Y")
    nominal_leak = training(raw, "host_port") - training(raw, "blind_port")
    same_estimate_negative = training(negative, "Y") - training(raw, "blind_port")
    true_stress = raw["oracle_mismatch"][:, :, raw["train_rx"]][:, :, :, raw["train_tx"]]
    blind_stress = raw["blind_mismatch"][:, :, raw["train_rx"]][:, :, :, raw["train_tx"]]
    null = np.zeros_like(delta)
    ident = np.broadcast_to(np.eye(delta.shape[-1]), (len(delta), delta.shape[-1], delta.shape[-1]))
    if "A" in online:
        np.testing.assert_allclose(online["K_virtual"], training(raw, "Y") @ online["A"],
                                   rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(online["residual_virtual"],
                                   (training(raw, "Y") - training(raw, "blind_port")) @ online["A"],
                                   rtol=1e-9, atol=1e-11)
    result = {
        "frequencies": raw["frequencies"].tolist(),
        "N_train": [len(raw["train_rx"]), len(raw["train_tx"])],
        "sigma_complex_rms": sigma.tolist(),
        "input_train_noise_realized_fraction": float(
            np.sqrt(power(training(raw, "Y") - training(raw, "host_port" if obs_negative else "positive_port"))
                    / power(training(raw, "positive_port")))),
        "noiseless_port_signal_fraction": float(np.sqrt(power(delta) / power(training(raw, "positive_port")))),
        "ordinary_detection": detection(delta, nominal_leak, data_difference,
                                       same_estimate_negative, sigma, ident),
        "coarse_original_audit": audit(raw, obs_negative),
        "blind_fit_valid": bool(online["fit_valid"]),
        "oracle_spectrum": spectrum_summary(ospec, host_spectrum, mu),
        "blind_spectrum": (spectrum_summary(online["eigenvalues"], online["host_eigenvalues"], online["mu"])
                           if "A" in online else None),
        "ranks": {},
    }
    for rank in RANKS:
        entry = {}
        candidates = {"oracle": oracle[:, :, :rank]}
        if "A" in online:
            candidates["blind"] = online["A"][:, :, :rank]
        for name, q in candidates.items():
            out = dict(focus=focus(u_true, raw["host_weight"], raw["weak_weight"], q),
                       exact_host_noise_only=sinr_comparison(delta, null, q, sigma),
                       controlled_true_host_stress=[
                           sinr_comparison(delta, leak, q, sigma) for leak in true_stress],
                       blind_stress=[sinr_comparison(delta, leak, q, sigma) for leak in blind_stress],
                       nominal_deployment=sinr_comparison(delta, nominal_leak, q, sigma),
                       detection=detection(delta, nominal_leak, data_difference,
                                           same_estimate_negative, sigma, q))
            out["host_scattered_power_retained"] = (
                power(training(raw, "host_port") @ q) / rank
                / (power(training(raw, "host_port")) / delta.shape[-1]))
            if out["detection"]["dprime_known_signature"] > result["ordinary_detection"]["dprime_known_signature"] + 1e-9:
                raise AssertionError("Transformed signature exceeds the full original information")
            entry[name] = out
        entry["port_oracle_absolute_upper"] = [
            port_bound(delta, leak, sigma, rank) for leak in [null, *true_stress, nominal_leak, *blind_stress]
        ]
        oracle_trials = entry["oracle"]["controlled_true_host_stress"][:2]
        or_min_gain = min(t["gain"] for t in oracle_trials)
        or_min_sinr = min(t["sinr"] for t in oracle_trials)
        oracle_pass = bool(or_min_gain >= 1.5 and or_min_sinr >= 1.)
        bl_min_gain = bl_min_sinr = None
        if "blind" in entry:
            blind = entry["blind"]
            blind_trials = ([blind["nominal_deployment"]] + blind["blind_stress"][:2]
                            + blind["controlled_true_host_stress"][:2])
            bl_min_gain = min(t["gain"] for t in blind_trials)
            bl_min_sinr = min(t["sinr"] for t in blind_trials)
        entry["gate"] = dict(
            oracle_min_gain=or_min_gain, oracle_min_sinr=or_min_sinr,
            blind_min_gain=bl_min_gain, blind_min_sinr=bl_min_sinr,
            oracle_pass=oracle_pass,
            same_rank_relative_pass=bool(not obs_negative and oracle_pass and online["fit_valid"]
                        and bl_min_gain is not None and bl_min_gain >= 2.),
            strict_blind_absolute_pass=bool(not obs_negative and oracle_pass and online["fit_valid"]
                                            and bl_min_gain is not None and bl_min_gain >= 2.
                                            and bl_min_sinr >= 1.))
        result["ranks"][str(rank)] = entry
    has_ideal = any(r["gate"]["oracle_pass"] for r in result["ranks"].values())
    result["ideal_scene_pass"] = has_ideal
    result["passing_blind_ranks"] = [
        int(rank) for rank, r in result["ranks"].items()
        if not obs_negative and has_ideal and online["fit_valid"]
        and r["gate"]["blind_min_gain"] is not None and r["gate"]["blind_min_gain"] >= 2.
    ]
    return result, oracle, oracle_wall


def data_file(out, subdir, name):
    return out / ("output" if name.startswith("ld26") else "") / subdir / f"{name}.npz"


def run(out):
    wall, cpu = perf_counter(), process_time()
    costs = {"online": {}, "oracle_beam_wall_s": {}}
    target = out / "results"
    target.mkdir(exist_ok=True)
    for obs in POSITIVE:
        for name in (obs, negative_id(obs)):
            costs["online"][name] = design(data_file(out, "online", name),
                                           target / f"{name}__beams.npz")
    rows, passed = {}, []
    for obs in POSITIVE:
        neg = negative_id(obs)
        positive, negative = (load(data_file(out, "raw", name)) for name in (obs, neg))
        for name, evidence in ((obs, positive), (neg, negative)):
            online = load(target / f"{name}__beams.npz")
            rows[name], oracle, elapsed = analyze_obs(evidence, positive, negative, online, name == neg)
            costs["oracle_beam_wall_s"][name] = elapsed
            np.savez_compressed(target / f"{name}__oracle.npz", A=oracle)
            if rows[name]["passing_blind_ranks"]:
                passed.append(name)
    write_json(target / "gate0_scores.json", dict(
        positive_ids=list(POSITIVE), contrast_scale_order=SCALES, gate0_passed=passed,
        port_bound_order=["noise_only", "true_-15", "true_+15", "true_-30", "true_+30",
                          "blind_nominal", "blind_-15", "blind_+15", "blind_-30", "blind_+30"],
        results=rows))
    costs.update(elapsed_s=perf_counter() - wall, cpu_s=process_time() - cpu)
    write_json(target / "cost_score.json", costs)
    print("Gate-0 passed:", ", ".join(passed) if passed else "none", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
