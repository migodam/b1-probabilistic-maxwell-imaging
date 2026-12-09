"""Score frozen full-wave q-plane predictions against independent cavity sweeps."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bench import read_json, spectrum, waves_at, write_json
from touchstone_io import Z0, read_s, s_to_y


def compare(manifest, output):
    spec = read_json(manifest)
    base = manifest.parent
    m = spec["measurement"]
    f, m0 = read_s(base / m["background"])
    n = m0.shape[-1]
    if n not in (2, 4):
        raise ValueError("Use a 2p or 4p q-plane dataset")
    m1 = waves_at(base, m["target"], n, f)
    predicted = spec["prediction"]
    p0, p1 = (waves_at(base, predicted[key], n, f) for key in ("background", "target"))
    ms, ps = m1-m0, p1-p0
    my, py = s_to_y(m1)-s_to_y(m0), s_to_y(p1)-s_to_y(p0)
    repeats = []
    repeat_waves = []
    for pair in spec["repeat_pairs"]:
        a, b = (waves_at(base, pair[key], n, f) for key in ("background", "target"))
        repeats.append(s_to_y(b)-s_to_y(a))
        repeat_waves.append(b-a)
    if len(repeats) < 3:
        raise ValueError("Provide at least three independent blank/reseat pairs to estimate noise")
    nodes = []
    for a,b in spec["held_channels"]:
        if not (1 <= a <= n and 1 <= b <= n):
            raise ValueError("Every held channel must use 1-based port numbering")
        nodes.append((a-1,b-1))
    held = set(nodes)
    if not held or any((b,a) not in held for a,b in held):
        raise ValueError("Provide the held channels and their reciprocal partners")
    idx = tuple(np.asarray(a) for a in zip(*sorted(held)))
    noise = np.maximum(np.sqrt(np.mean(abs(np.asarray(repeats))**2, axis=0)), 1e-8)
    maskf = np.zeros(len(f), bool)
    for a,b in spec.get("band_ghz", [[.5,4.]]):
        maskf |= (f >= a*1e9) & (f <= b*1e9)
    if not np.any(maskf):
        raise ValueError("No frequency is covered by the frozen band")
    signal = my[:, *idx]
    prediction = py[:, *idx]
    sig = noise[:, *idx]
    snr = abs(signal)/sig
    use = (snr >= 10) & maskf[:, None]
    coverage = np.count_nonzero(use) / (len(held) * np.count_nonzero(maskf))
    norm = np.linalg.norm((signal/sig)[use])
    pct = (float(100*np.linalg.norm(((signal-prediction)/sig)[use])/norm) if norm else None)
    wave_difference = (ms-ps)[:, *idx]
    wave_noise = np.maximum(np.sqrt(np.mean(abs(np.asarray(repeat_waves))**2, axis=0)), 1e-8)
    wave_rms_sigma = (float(np.sqrt(np.mean(abs((wave_difference/wave_noise[:, *idx])[use])**2)))
                      if np.any(use) else None)
    wave_rms_abs = (float(np.sqrt(np.mean(abs(wave_difference[use])**2))) if np.any(use) else None)
    passive = {key: float(spectrum(values).max()) for key,values in
               (("measured_empty",m0),("measured_target",m1),("fullwave_empty",p0),("fullwave_target",p1))}
    write_json(output, {"weighted_delta_q_error_pct": pct, "coverage_at_snr10": coverage,
                        "held_raw_delta_s_rms_sigma": wave_rms_sigma,
                        "held_raw_delta_s_rms_absolute": wave_rms_abs,
                        "held_channels": sorted(map(list, spec["held_channels"])),
                        "field_error_and_snr_gate": bool(coverage >= .8 and pct is not None and pct <= 10),
                        "reciprocity_pairs_used": True, "passivity_sigmas": passive})
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream)
        rows.writerow(("f_Hz", "recv", "source", "used", "snr", "W_data_re", "W_data_im",
                       "W_em_re", "W_em_im", "U_data_re_mS", "U_data_im_mS", "U_em_re_mS", "U_em_im_mS"))
        for k in np.flatnonzero(maskf):
            for h, (a,b) in enumerate(sorted(held)):
                wave, wave_em = ms[k,a,b], ps[k,a,b]
                value, value_em = my[k,a,b]*1000/Z0, py[k,a,b]*1000/Z0
                rows.writerow((f[k], a+1, b+1, int(use[k,h]), snr[k,h], wave.real, wave.imag,
                               wave_em.real, wave_em.imag, value.real, value.imag, value_em.real, value_em.imag))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
