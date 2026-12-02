"""Export sealed material maps and optionally model-only scattered fields for publication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_fresnel import HERE, save_json, save_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, default=HERE / "FRESNEL_PREDICTION_SEAL.json")
    parser.add_argument("--output", type=Path, default=HERE / "public_predictions")
    parser.add_argument("--include-modeled-scattered", action="store_true")
    args = parser.parse_args()
    seal = json.loads(args.seal.read_text())
    material_records = []
    all_chi = {}
    for row in seal["predictions"]:
        source = Path(row["path"])
        if source.stat().st_size != row["bytes"]:
            raise ValueError(f"Sealed source changed: {source}")
        id_ = row["obs_id"] + "__" + row["route"]
        with np.load(source, allow_pickle=False) as original:
            all_chi[id_] = original["chi"]
            if args.include_modeled_scattered:
                output_values = {"chi": original["chi"]}
                for key in original:
                    if key.startswith("f") and key.endswith("_scattered"):
                        output_values[key] = original[key]
                save_npz(args.output / "modeled_scatter" / f"{id_}.npz", **output_values)
        material_records.append(dict(observation_id=row["obs_id"], route=row["route"], material_array=id_))
    save_npz(args.output / "fresnel_material_maps.npz", **all_chi)
    save_json(args.output / "INDEX.json", dict(
        fields=["chi", "modeled scattered"] if args.include_modeled_scattered else ["chi"],
        phase_data="Measured port voltages, amplitudes and blank references are excluded.",
        cases=material_records,
    ))
    print(f"exported={len(material_records)} prediction bundles")


if __name__ == "__main__":
    main()
