"""Proposed 2005 additions and joint original-field qualification."""
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from exact import Ports, norm2
from prepare import DATA, DIR3, HERE, inherited, load


def make_views():
    dest = DATA/"manifest.json"
    manifest = json.loads(dest.read_text())
    have = {c["id"] for c in manifest["cases"]}
    int6 = "fresnel_2005_FoamDielIntTM_6GHz__interleaved"
    ext6 = "fresnel_2005_FoamDielExtTM_6GHz__interleaved"
    ext8 = "fresnel_2005_FoamDielExtTM_8GHz__interleaved"
    joint = "fresnel_2005_FoamDielExtTM__joint_6_8GHz"
    cases = [(int6, "FoamDielIntTM", [int6], ["6"], 14.),
             (ext8, "FoamDielExtTM", [ext8], ["8"], 14.),
             (joint, "FoamDielExtTM", [ext6,ext8], ["6","8"], 22.)]
    for ident, cluster, origins, freqs, budget in cases:
        if ident in have:
            continue
        packs = [inherited(origin) for origin in origins]
        if len(packs)>1:
            for key in ("source_only", "receiver_only", "double", "joint_physical", "train_mask"):
                if not np.array_equal(packs[0][1][key], packs[1][1][key]):
                    raise ValueError(f"Cross-frequency mask mismatch {key}")
        for (online, offline), band in zip(packs, freqs, strict=True):
            online["delta"] = np.asarray(.15*np.linalg.norm(online["Y"]))
            filename = f"{ident}--{band}.npz"
            np.savez_compressed(DATA/"online"/filename, **online)
            np.savez_compressed(DATA/"offline"/filename, **offline)
        manifest["cases"].append(dict(id=ident, group="fresnel", cluster=cluster,
                                       originals=origins, bands=freqs, wall_cap_s=budget))
    dest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    return ext6, ext8, joint


def check_joint(ext6, ext8, joint):
    from score_campaign import OfflineReplay
    wall, cpu = perf_counter(), process_time()
    endpoints = []
    origins = (ext6, ext8)
    folds = ("held_source_only", "held_receiver_only", "held_double")
    ops = [OfflineReplay(*inherited(i)) for i in origins]
    for origin in origins:
        for arm in ("dbim", "hard_cie", "soft_cie"):
            archive = load(DIR3/"results/main"/origin/(arm+".npz"))
            material = archive["result__selected_m"]
            rows = [replay.predict(material)[0] for replay in ops]
            worst = max(row[key] for key in folds for row in rows)
            endpoints.append(dict(origin=origin, arm=arm, ports=rows, worst_held=worst))
    best = min(endpoints, key=lambda r: r["worst_held"])
    qualified = best["worst_held"] < .90
    rows = [dict(case=joint, band=band, group="fresnel", qualified=qualified,
                 scope="historical same-material joint-port audit; best of prestated legacy candidates",
                 selected=best, all_endpoints=endpoints) for band in ("6","8")]
    (HERE/"upper_fresnel_joint.json").write_text(json.dumps(dict(rows=rows,
        wall_s=perf_counter()-wall,cpu_s=process_time()-cpu), indent=2)+"\n")
    print("same material joint evidence", best["origin"], best["arm"], best["worst_held"], qualified)


if __name__ == "__main__":
    choices = make_views()
    with threadpool_limits(limits=1, user_api="blas"):
        check_joint(*choices)
