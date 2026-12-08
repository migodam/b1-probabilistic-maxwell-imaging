"""Check whether additional boundary constraints stabilize a frozen cylinder."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from run import predict, read_packet, save_predictions, write_json
from surface_cyclic import CyclicSurfaceSystem, LEVELS


FREQUENCIES = (4000, 7500, 7750, 8000)
REPLAY_LEVELS = (1, 2)


class OversampledBoundary(CyclicSurfaceSystem):
    levels = tuple((angles, sources, tuple(2 * n for n in collocation))
                   for angles, sources, collocation in LEVELS)


def difference(first, second, keys):
    groups = {f"{f}_{pol}": (keys[:, 0] == f) & (keys[:, 4] == index)
              for f in FREQUENCIES for index, pol in enumerate(("PP", "TP"))}
    groups["7.5_to_8_GHz_TP"] = (keys[:, 0] >= 7500) & (keys[:, 4] == 1)
    output = {}
    for key, mask in groups.items():
        if not mask.any():
            continue
        error = first[mask] - second[mask]
        reference = second[mask]
        magnitude = float(np.linalg.norm(reference))
        output[key] = {"channels": int(mask.sum()),
                       "rms_absolute_complex_gap": float(np.linalg.norm(error) / np.sqrt(mask.sum())),
                       "relative_gap": float(np.linalg.norm(error) / magnitude) if magnitude > 0 else None}
    return output


def run(args):
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in device:
        raise RuntimeError("This paired diagnostic runs on the original Colab T4")
    source = args.sealed / args.case
    frozen = json.loads((source / "SEALED.json").read_text())
    calibration, (_, _, queries) = read_packet(args.online, args.case)
    if (frozen["case"], frozen["cylinder_backend"], frozen["calibration_id"]) != (args.case, "cyclic", calibration.id):
        raise ValueError("The numeric comparison must reuse the exact sealed cylinder and calibration")
    shape = frozen["shape_SI"]
    selected = np.isin(queries[:, 0], FREQUENCIES)
    keys = queries[selected]
    geometry = calibration.geometry(1, .16)
    output = args.out / args.case
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").is_file():
        return
    waves, details, comparisons = {}, {}, {}
    for level in REPLAY_LEVELS:
        with np.load(source / f"level_{level}_predictions.npz", allow_pickle=False) as original:
            if not np.array_equal(original["keys"], queries):
                raise ValueError("The original and diagnostic prediction keys differ")
            baseline = original["waveform"][selected]
        start = perf_counter()
        wave, state = predict(cp, shape, geometry, calibration, keys, "cylinder", level,
                              audit=True, cylinder_system=OversampledBoundary)
        cp.cuda.get_current_stream().synchronize()
        elapsed = perf_counter() - start
        waves[level] = wave
        details[level] = {"seconds": elapsed, "oversampled": state,
                          "original": {str(f): frozen["observation_checks"][str(level)]["held_state"][str(f)]
                                       for f in FREQUENCIES}}
        comparisons[str(level)] = difference(baseline, wave, keys)
        save_predictions(output / f"oversampled_{level}.npz", keys, wave)
        print(f"{args.case} level {level}: {elapsed:.2f} s", flush=True)
    write_json(output / "result.json", {"case": args.case, "device": device, "shape_SI": shape,
        "calibration_id": calibration.id, "changed": "twice the wall and cap collocation rings per Fourier mode",
        "same_level_original_vs_oversampled": comparisons, "levels": details,
        "oversampled_1_vs_2": difference(waves[1], waves[2], keys)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, default=Path("data/iop_processed"))
    parser.add_argument("--sealed", type=Path, default=Path("interface_cyclic"))
    parser.add_argument("--out", type=Path, default=Path("interface_boundary_audit"))
    parser.add_argument("--case", choices=("cylinder_fixed", "cylinder_free"), default="cylinder_fixed")
    run(parser.parse_args())
