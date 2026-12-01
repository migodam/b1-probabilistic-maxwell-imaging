"""Generate and preserve the full complex observation arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from design import (AMPLITUDE, DELTA_LEVELS, FINE_H, FREQ, H, HELD_R, HELD_S,
                    NAMES, NOISE_FRAC, SIGMA_LEVELS, TRAIN_R, TRAIN_S, fractions,
                    make_waves, material, observation_id, spectrum_cases)


A = "A"
B_LEVELS = {"B_low": .03, "B_mid": .15, "B_high": .60}
C = "C"
C_DELTA = 2.4
C_SIGMA = .15
ENDPOINT_FLAT = "B_endpoint_D60"


def loss_key(s):
    return f"loss_{round(s*1000):03d}"


def delta_key(d):
    return "B_mid" if d == 0 else "C" if d == C_DELTA else f"D_delta_{round(d*10):02d}"


def cases():
    out = {A: (0., 0., {})}
    for sigma in SIGMA_LEVELS[1:]:
        label = next((k for k, s in B_LEVELS.items() if s == sigma), loss_key(sigma))
        out[label] = (float(sigma), 0., {})
    for delta in DELTA_LEVELS[1:]:
        out[delta_key(delta)] = (C_SIGMA, float(delta), {})
    for key, (tau, ratio) in spectrum_cases().items():
        if key != "equal_tau_split_sigma":
            out[key] = (C_SIGMA, C_DELTA, {"tau": tau, "ratio": ratio})
    return out


def predict(waves, q):
    return AMPLITUDE * np.array([wave.solve(m)[0] for wave, m in zip(waves, q, strict=True)])


def contrasts(waves, weights, sigma, delta, kwargs):
    return np.array([material(wave.f_ghz, sigma, delta, **kwargs) @ weights for wave in waves])


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def run(out):
    data = out / "observations"
    data.mkdir(exist_ok=True, parents=True)
    waves = make_waves()
    fine = make_waves(step=FINE_H)
    case_items = cases()
    masks = {n: fractions(waves[0], n) for n in NAMES}
    baseline = [predict(waves, contrasts(waves, masks[n], 0, 0, {})) for n in NAMES]
    rms = float(np.sqrt(np.mean(np.abs(baseline)**2)))
    noise_rms = rms * NOISE_FRAC
    write_json(out / "acquisition.json", {
        "band_ghz": FREQ.tolist(), "input_energy": float(AMPLITUDE**2 * len(FREQ) * 12),
        "applied_amplitude": AMPLITUDE, "reference_rms": rms, "noise_complex_rms": noise_rms,
        "primary_h_m": H, "fine_h_m": FINE_H, "source_angles_rad": waves[0].source_angles.tolist(),
        "receiver_xy_m": waves[0].receiver_xy.tolist(), "train_source_indices": TRAIN_S.tolist(),
        "train_receiver_indices": TRAIN_R.tolist(), "held_source_indices": HELD_S.tolist(),
        "held_receiver_indices": HELD_R.tolist(),
    })
    rows = []
    for i, n in enumerate(NAMES):
        rng = np.random.default_rng(2026120200+i)
        unit_noise = (rng.standard_normal(baseline[i].shape) +
                      1j*rng.standard_normal(baseline[i].shape)) / np.sqrt(2)
        np.savez_compressed(data / f"{n}_geometry.npz", xy=waves[0].xy, frac=masks[n],
                            noise_unit=unit_noise, xy_fine=fine[0].xy, frac_fine=fractions(fine[0], n),
                            frequencies_ghz=FREQ, train_s=TRAIN_S, train_r=TRAIN_R,
                            held_s=HELD_S, held_r=HELD_R)
        for grid, ops, frac, keys in (
            ("primary", waves, masks[n], case_items.keys()),
            ("h50", fine, fractions(fine[0], n), ("A", "B_high", "C", delta_key(6.0))),
        ):
            for key in keys:
                s, d, kw = case_items[key]
                m = contrasts(ops, frac, s, d, kw)
                clean = baseline[i] if key == A and grid == "primary" else predict(ops, m)
                obs_id = observation_id(n, key, grid)
                np.savez_compressed(data / f"{obs_id}.npz", clean=clean, noise=noise_rms*unit_noise,
                                    observed=clean+noise_rms*unit_noise, f_ghz=FREQ,
                                    region_q=np.array([material(f, s, d, **kw) for f in FREQ]))
                rows.append([n, obs_id, key, grid, s, d, f"observations/{obs_id}.npz"])
        print(f"frozen {n}", flush=True)
    with (out / "observation_index.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["specimen", "observation_id", "case", "truth_grid", "sigma_strong_sm",
                         "delta_eps_strong", "path"])
        writer.writerows(rows)
    print(f"{len(rows)} frozen observations, fixed complex noise RMS {noise_rms:.7g}", flush=True)


def endpoint_control(out, name):
    """Match D's largest-dispersion complex 3 GHz map and remove the Debye pole."""
    data = out / "observations"
    with np.load(data / f"{observation_id(name, delta_key(6.))}.npz") as archive:
        endpoint, noise = archive["region_q"][-1], archive["noise"]
        d_last = archive["clean"][-1]
    with np.load(data / f"{name}_geometry.npz") as archive:
        weights = archive["frac"]
    region = endpoint.real + 1j*endpoint.imag*FREQ[-1]/FREQ[:, None]
    clean = predict(make_waves(), region @ weights)
    np.testing.assert_allclose(clean[-1], d_last, atol=1e-12, rtol=1e-11)
    obs_id = observation_id(name, ENDPOINT_FLAT)
    np.savez_compressed(data / f"{obs_id}.npz", clean=clean, noise=noise, observed=clean+noise,
                        f_ghz=FREQ, region_q=region)
    print(f"frozen {obs_id}, 3 GHz complex field matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--endpoint-control", choices=NAMES)
    args = parser.parse_args()
    if args.endpoint_control:
        endpoint_control(args.out, args.endpoint_control)
    else:
        run(args.out)
