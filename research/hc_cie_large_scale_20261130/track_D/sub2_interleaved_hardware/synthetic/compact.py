"""Preserve the exact released public 2D observations without repeating shared matrices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from acquire import save_npz
import numpy as np

OP_FIELDS = ("E", "S", "centers", "radius", "k")


def pack(archive, run):
    manifest = (run/"MANIFEST.json").read_text()
    rows = json.loads(manifest)["rows"]
    operators, keys, names, payloads, metadata = {}, [], [], [], []
    for row in rows:
        for obs in row["observations"]:
            name, layout = obs["id"], obs["layout"]
            with np.load(run/"source_arrays/data/public"/f"{name}.npz", allow_pickle=False) as source:
                if layout not in operators:
                    operators[layout] = {key:source[key] for key in OP_FIELDS}
                else:
                    for key in OP_FIELDS:
                        if not np.array_equal(operators[layout][key], source[key]):
                            raise ValueError(f"Public observations differ in {key} for {layout}")
                keys.append(layout)
                names.append(name)
                payloads.append(source["Y"])
                metadata.append(str(source["case_json"]))
    flat_ops = {f"op_{l}_{key}":arr for l, op in operators.items() for key, arr in op.items()}
    save_npz(archive, layout=np.asarray(keys), observation=np.asarray(names), Y=np.asarray(payloads),
             case_json=np.asarray(metadata), manifest_json=np.asarray(manifest),
             geometry_json=np.asarray((run/"GEOMETRY.json").read_text()), **flat_ops)


def restore(archive, run):
    run.mkdir(parents=True, exist_ok=True)
    with np.load(archive, allow_pickle=False) as source:
        for name in ("manifest", "geometry"):
            (run/f"{name.upper()}.json").write_text(str(source[f"{name}_json"]))
        layouts, names, payloads, metadata = (source[key] for key in ("layout", "observation", "Y", "case_json"))
        operators = {layout:{key:source[f"op_{layout}_{key}"] for key in OP_FIELDS} for layout in set(layouts)}
        for layout, obs, y, settings in zip(layouts, names, payloads, metadata, strict=True):
            save_npz(run/"source_arrays/data/public"/f"{obs}.npz", **operators[layout],
                     case_json=np.asarray(settings), Y=y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "restore"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    (pack if args.action=="pack" else restore)(args.archive, args.run)


if __name__ == "__main__":
    main()
