"""Score both matched refinement branches once their legal fits have been sealed."""

import argparse
import json
from pathlib import Path

import numpy as np

from blind_models import CENTER, WIDTH, Chart
from phantoms import profile
from score_blind import holdout_scores, material_metrics


def score(args):
    files = [args.candidates / f"{args.case}__n{grid}.npz" for grid in (14, 20)]
    if not all(path.is_file() for path in files):
        raise ValueError("Seal the two matched branches before reading the held wave packet")
    with np.load(args.data / "legal" / f"{args.case}.npz", allow_pickle=False) as legal:
        meta = {key: legal[key] for key in ("gap", "loss", "reference", "fixed_tuner", "qualified")}
    with np.load(args.data / "sealed" / f"{args.case}.npz", allow_pickle=False) as private:
        packet = {**meta, **{key: private[key] for key in private.files}}
    values = (np.arange(50)+.5)*WIDTH/50-WIDTH/2
    points = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1,3)+CENTER
    truth = profile(points, {key[6:]: value for key, value in packet.items() if key.startswith("truth_")})
    args.out.mkdir(parents=True, exist_ok=True)
    report, bank = {}, {}
    for path in files:
        with np.load(path, allow_pickle=False) as candidate:
            material, variant = candidate["material"], str(candidate["chart"])
            measured = {key: float(candidate[key]) for key in ("training_rms_sigma", "setup_seconds", "fit_seconds")}
            grid = str(candidate["n"])
        recovered = np.concatenate([Chart(section, variant).evaluate(material).real
                                    for section in np.array_split(points, 24)])
        results = holdout_scores(args, material, packet, "full", variant, bank, args.out / path.name)
        report[grid] = {**measured, "material": material_metrics(recovered, truth), "held": results}
    dest = args.out / f"{args.case}.json"
    dest.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "candidates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.set_defaults(n=[24,32], scheme="spectral_surface", workers=1)
    score(parser.parse_args())
