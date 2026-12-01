"""Export the frozen historical training-only subset and exact study roster."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import numpy as np
from scipy.special import hankel1, jv

from part1_io import HERE, PARENT, read_json, save_npz, write_json
import campaign_inputs as archive

BLOCKS = {
    "austria": archive.AUSTRIA_IDS,
    "r13": archive.R13_IDS,
    "r14": archive.R14_IDS,
    "srap": archive.SRAP_FULL+archive.SRAP_HALF,
    "fresnel_original": archive.FRESNEL_2005_IDS,
    "fresnel_2001": archive.FRESNEL_2001_IDS,
    "fresnel_2005_balanced": archive.FRESNEL_2005_BALANCED_IDS,
}


def historical_object(group, key):
    if group=="austria":
        return "Austria"
    if group=="srap":
        return key.split("__")[0]
    if group.startswith("fresnel"):
        for obj in ("FoamTwinDiel", "FoamDielInt", "FoamDielExt", "dielTM_dec8f", "twodielTM_8f"):
            if obj in key:
                return obj
        raise ValueError(key)
    return key


def legacy_grid(side, length, k0, source_ids, receiver_ids, radius_fraction):
    axis = (np.arange(side, dtype=float)+.5)*length/side-length/2
    grid = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1).reshape(-1,2)
    src = 2*np.pi*source_ids/12 + .071
    rx = 2*np.pi*receiver_ids/48 + .031
    sources = 1.4*np.column_stack((np.cos(src), np.sin(src)))
    receivers = 1.1*np.column_stack((np.cos(rx), np.sin(rx)))
    radius = radius_fraction*length/side
    B = .25j*hankel1(0, k0*np.linalg.norm(grid[:,None]-sources[None,:], axis=2))
    S = .5j*np.pi*k0*radius*jv(1, k0*radius)*hankel1(
        0, k0*np.linalg.norm(receivers[:,None]-grid[None,:], axis=2))
    return grid, radius, B, S


def regrid_legacy(source, out, key, meta):
    """Keep the archived complex fields and change the inverse discretization only."""
    case = archive.load_case(key, bundle=source)
    radius_fraction = case.radius/case.dx
    k0, length = case.k0, case.roi_L
    args = (length, k0, case.source_ids, case.receiver_ids, radius_fraction)
    native, _, old_b, old_s = legacy_grid(case.shape[0], *args)
    errors = [float(np.linalg.norm(new-old)/np.linalg.norm(old))
              for new, old in ((native,case.centers),(old_b,case.B),(old_s,case.S))]
    if max(errors)>2e-13 or np.ptp(case.m_init)>0:
        raise ValueError(f"Legacy acquisition cannot be independently regrown for {key}: {errors}")
    target = (16,16)
    grid, radius, B, S = legacy_grid(target[0], *args)
    op = f"r13_r14_native24_to16_rx{case.nr}"
    operator_path = out/"operators"/f"{op}.npz"
    save_npz(operator_path, S=S, centers=grid, kernel0=archive._kernel(grid, target, radius, k0),
             shape=np.asarray(target), k0=np.asarray(k0), radius=np.asarray(radius))
    save_npz(out/"observations"/f"{key}.npz", B=B, Y=case.Y, mask=case.mask,
             source_ids=case.source_ids, receiver_ids=case.receiver_ids,
             m_init=np.full(len(B),case.m_init[0]))
    m = dict(meta, operator_id=op, shape=list(target))
    m.pop("stored_as", None)
    m["metadata"] = dict(meta["metadata"], cross_grid=True, inverse_side=16,
        archived_inverse_side=24, native_matrix_relative_replay_error=errors,
        inverse_discretization="rebuild_from_frozen_ports_24_forward_16_inverse")
    operator = dict(shape=list(target), radius=radius, k0=k0, bytes=operator_path.stat().st_size)
    return m, op, operator


def prepare_observations(source, out):
    manifest=read_json(source/"manifest.json")
    obs, ops, copied = {}, {}, set()
    roster = []
    for group, ids in BLOCKS.items():
        for key in ids:
            meta = manifest["observations"][key]
            if group in ("r13","r14") and not meta["metadata"]["cross_grid"]:
                meta, op, operator_meta = regrid_legacy(source, out, key, meta)
                ops[op] = operator_meta
            else:
                op = meta["operator_id"]
                canonical = meta.get("stored_as", key)
                for folder, item in (("observations", canonical), ("operators", op)):
                    rel = Path(folder)/(item+".npz")
                    if rel not in copied:
                        (out/folder).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source/rel, out/rel)
                        copied.add(rel)
                ops[op] = manifest["operators"][op]
            obs[key] = meta
            roster.append(dict(id=key, object_id=historical_object(group, key),
                               block=group, bundle="archive", channels=meta["channels"],
                               measured=meta["measured"], group=(
                                   "history" if group in ("r13","r14","srap")
                                   else "fresnel" if group.startswith("fresnel") else group)))
    mix = dict(schema=manifest["schema"], ids=list(obs), observations=obs, operators=ops)
    write_json(out/"manifest.json", mix)
    return roster


def generated(group, path):
    if not path.exists():
        return []
    rows = read_json(path)["observations"]
    return [dict(id=k, object_id=m["object_id"], block=group, bundle=group,
                 channels=m["channels"], measured=False, group=group) for k,m in rows.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE/"inputs")
    args = p.parse_args()
    out = args.output
    roster = prepare_observations(PARENT/"supplement_online", out/"archive")
    roster.extend(generated("development", out/"development/manifest.json"))
    roster.extend(generated("primary", out/"primary/manifest.json"))
    unique = len({(r["group"],r["object_id"]) for r in roster})
    assert len({r["id"] for r in roster}) == len(roster)
    summary=dict(count=len(roster), by_group=dict(Counter(r["group"] for r in roster)),
                 by_block=dict(Counter(r["block"] for r in roster)), independent_units=unique)
    write_json(HERE/"ROSTER.json", dict(observations=roster, summary=summary))
    print(summary)


if __name__=="__main__":
    main()
