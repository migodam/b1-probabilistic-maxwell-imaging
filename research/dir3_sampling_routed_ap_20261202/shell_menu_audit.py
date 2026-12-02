"""Replay every frozen scalar proposal on both closed-shell contracts after sealing."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import DATA, load_online
from engine import EngineSettings
from run_campaign import HERE, atomic_arrays, atomic_record, case_id_of, cases_from_manifest, selected_cases
from score_campaign import OfflineReplay, closed_shell_material, closed_shell_regions, indicator_metrics, material_metrics, read_member


def replay_shell(row, dataset, sealed, out):
    identifier = case_id_of(row)
    pack = load_online(identifier, dataset)
    with np.load(dataset / "offline" / f"{identifier}.npz", allow_pickle=False) as source:
        private = {key: source[key] for key in source.files}
    replay = OfflineReplay(pack, private)
    weights = closed_shell_regions(private)
    vertex = replay.predict(private["certificate_vertex"])[0]["phi"]
    receipt = sealed / identifier / "init_pr_reset.json"
    record = json.loads(receipt.read_text())
    if record["status"] != "sealed":
        raise ValueError("The closed-shell proposal audit requires a sealed sampling arm")
    initialized = record["result"]["initializer"]
    maps = initialized["support_maps"]
    if set(maps) != {"osm", "dsm", "lsm", "focus"}:
        raise ValueError("The primary arm must have completed all four shape maps")
    with np.load(receipt.with_suffix(".npz"), allow_pickle=False) as store:
        audit_maps = {name: read_member(initialized, store, "indicator_maps", name) for name in maps}
        patterns = {name: read_member(initialized, store, "support_maps", name) for name in maps}
    proposals, arrays = [], dict(archive_vertex=private["certificate_vertex"])
    lower, upper = pack["lower"], pack["upper"]
    for name, pattern in patterns.items():
        core = np.where(pattern >= .80, pattern, 0.0)
        for idx, (amplitude, component) in enumerate(EngineSettings().amplitude_pairs):
            material = np.clip(upper * (amplitude * pattern + component * core), lower, upper)
            physical, fields = replay.predict(material)
            scores = material_metrics(material, private)
            scores.update(closed_shell_material(material, private["material"], weights))
            key = f"{name}_{idx}"
            arrays[f"{key}_m"] = material
            arrays[f"{key}_train"] = fields["training"]
            arrays[f"{key}_hold"] = fields["held"]
            proposals.append({"sampler": name, "amp_fraction": amplitude, "core_fraction": component,
                              "id": key, "above_air": physical["phi"] >= .5,
                              "below_strict_vertex": physical["phi"] < vertex - 1e-10,
                              **physical, **scores})
    result = {"observation_id": identifier, "loss": float(pack["loss"]), "vertex_phi": vertex,
              "proposal_count": len(proposals), "below_air": sum(not item["above_air"] for item in proposals),
              "below_vertex": sum(item["below_strict_vertex"] for item in proposals),
              "lead": min(proposals, key=lambda item: item["phi"]),
              "maps": {name: indicator_metrics(values.reshape(replay.volume.shape), private) for name, values in audit_maps.items()},
              "proposals": proposals}
    atomic_arrays(out / f"{identifier}.npz", arrays)
    atomic_record(out / f"{identifier}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--out", type=Path, default=HERE / "results/shell_menu_audit")
    args = parser.parse_args()
    views = selected_cases(cases_from_manifest(args.data_root / "manifest.json"), set(), "closed_shell")
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        cases = [replay_shell(row, args.data_root, args.sealed, args.out) for row in views]
    atomic_record(args.out / "summary.json", {x["observation_id"]: {key: x[key] for key in
                  ("loss", "vertex_phi", "proposal_count", "below_air", "below_vertex", "lead")} for x in cases})
    print([(x["observation_id"], x["below_air"], x["below_vertex"], x["lead"]["phi"]) for x in cases])


if __name__ == "__main__":
    main()
