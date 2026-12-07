"""Score sealed complex predictions by original acquisition keys."""

import argparse
import json
from pathlib import Path

import numpy as np


def index(keys):
    return {tuple(row): number for number, row in enumerate(keys)}


def score(design_path, predictions_path, held_path, observation, noise_path, *, select_keys=None):
    with np.load(design_path, allow_pickle=False) as packet:
        design = packet["keys"]
    if select_keys is not None:
        design = design[select_keys(design)]
    with np.load(predictions_path, allow_pickle=False) as packet:
        keys, waveform = packet["keys"], packet["waveform"]
    if not np.array_equal(keys, design) or waveform.shape != (len(design),):
        raise ValueError("Predictions must include every requested key, in request order")
    if not np.iscomplexobj(waveform) or np.any(~np.isfinite(waveform)):
        raise ValueError("Every prediction must be a finite complex value")
    with np.load(held_path, allow_pickle=False) as packet:
        positions = index(design)
        eval_keys = packet["keys"]
        data, groups = packet[observation], packet["group"]
    if select_keys is not None:
        include = select_keys(eval_keys)
        eval_keys, data, groups = eval_keys[include], data[include], groups[include]
    selected = np.array([positions[tuple(row)] for row in eval_keys], dtype=int)
    delta_sq = abs(waveform[selected] - data)**2
    ref_sq = abs(data)**2
    sigma = None
    if noise_path:
        with np.load(noise_path, allow_pickle=False) as packet:
            if len(index(packet["frequency_pol"])) != len(packet["frequency_pol"]):
                raise ValueError("Noise table has duplicate frequency/polarization keys")
            by_key = dict(zip(map(tuple, packet["frequency_pol"]), packet["complex_rms"], strict=True))
        sigma = np.array([by_key[(frequency, pol)] for frequency, _, _, _, pol in eval_keys])
        if np.any(~np.isfinite(sigma) | (sigma <= 0)):
            raise ValueError("Independent noise standard must provide positive finite levels")
    result = []
    for group in np.unique(groups):
        grouped = groups == group
        for freq in (None, *np.unique(eval_keys[grouped, 0])):
            chosen = grouped if freq is None else grouped & (eval_keys[:, 0] == freq)
            mse = float(np.mean(delta_sq[chosen]))
            ref_mse = float(np.mean(ref_sq[chosen]))
            result.append({
                "group": str(group), "frequency_MHz": None if freq is None else int(freq),
                "rows": int(np.sum(chosen)), "absolute_complex_rms": mse**0.5,
                "rel_l2": (mse / ref_mse)**0.5 if ref_mse else None,
                "zero_predictor_skill": 1 - mse / ref_mse if ref_mse else None,
                "noise_normalized_rms": None if sigma is None else float(np.sqrt(
                    np.mean(delta_sq[chosen] / sigma[chosen]**2))),
            })
    return {"observation": observation, "groups": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--observation", choices=("raw_difference", "iop_scatter"), required=True)
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.design, args.predictions, args.held, args.observation, args.noise)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
