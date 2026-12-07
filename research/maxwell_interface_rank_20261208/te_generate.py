"""Create private TE labels and independent FVM scoring packets before inversion."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from time import perf_counter

import numpy as np

from te_setup import BASE, BASE_GROUP, FVM, HOLD, IDS, K, LEGAL, MATCHED, PROPOSALS, SEALED, SIGMA
from te_setup import choose_oed, map_descriptors, receivers
from materials import polygon_mask
from te_fvm import TEFluxReference


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def rect(a, b):
    return np.array([[-a, -b], [a, -b], [a, b], [-a, b]])


def geometry(index, rng):
    if index == 0:
        shapes = [(np.array([[-.31, -.16], [.27, -.24], [.31, .12], [.07, .26], [-.26, .21]]), [0., 0.])]
    elif index == 1:
        shapes = [(np.array([[-.35, -.18], [.34, -.18], [.34, -.02], [-.06, -.02],
                             [-.06, .27], [-.35, .27]]), [0., 0.])]
    elif index == 2:
        shapes = [(np.array([[-.38, -.030], [.36, -.026], [.40, .025], [-.33, .035]]), [0., 0.])]
    else:
        shapes = [(rect(.32, .026), [.03, .066]), (rect(.28, .027) @ rotation(.09).T, [-.04, -.064])]
    angle = rng.uniform(-.72, .72)
    location = rng.uniform(-.19, .19, 2)
    final = [(poly * rng.uniform(.83, 1.13, 2) + center) @ rotation(angle).T + location
             for poly, center in shapes]
    chi = rng.uniform(3.6, 5.6, len(final))
    return final, chi


def epsilon(polys, chi, x, y):
    contrast = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
    for p, v in zip(polys, chi, strict=True):
        contrast = np.where(polygon_mask(x, y, p), v, contrast)
    return (1. + contrast,)


def scatter(polys, chi, groups, ppw):
    answer, stats = {}, {}
    for f in sorted({item[0] for item in groups.values()}):
        exact = {key: item for key, item in groups.items() if item[0] == f}
        all_source = np.unique(np.concatenate([item[1] for item in exact.values()]))
        solver = TEFluxReference(ppw, k=f*K, exterior_ratio=2.5, pml_start=MATCHED[1],
                                 pml_width=MATCHED[2], damping=MATCHED[3])
        fields, diagnostics = solver.solve(lambda x, y: epsilon(polys, chi, x, y), all_source,
                                           samples=9 if ppw==FVM[0] else 13)
        stats[f] = {key: value for key, value in diagnostics.items()}
        for view, (_, tx, angle) in exact.items():
            xy, polar = receivers(angle)
            which = np.searchsorted(all_source, tx)
            answer[view] = solver.receivers(fields["scattered_h"][:, :, which], xy, polar)
        del fields, solver
    return answer, stats


def create(item):
    index, seed, choice = item
    now = perf_counter()
    rng = np.random.default_rng(seed)
    polys, chi = geometry(index, rng)
    groups = {"base": BASE_GROUP, "repeat": BASE_GROUP, "oed": PROPOSALS[choice], **HOLD}
    coarse, coarse_stats = scatter(polys, chi, groups, FVM[0])
    fine, fine_stats = scatter(polys, chi, groups, FVM[1])
    noise = {view: (rng.normal(size=shape.shape) + 1j*rng.normal(size=shape.shape))*SIGMA/np.sqrt(2)
             for view, shape in fine.items()}
    obs = {view: raw + noise[view] for view, raw in fine.items()}
    ident = IDS[index]
    legal = {"observation_id": ident, "sigma": SIGMA, "oed_block": choice}
    for view in ("base", "repeat", "oed"):
        legal.update(map_descriptors(view, groups[view]))
        legal[view+"_data"] = obs[view]
    scored = {f"{key}_{view}": vector for key, payload in
              (("clean", fine), ("noisy", obs), ("meshcheck", coarse), ("noise", noise))
              for view, vector in payload.items()}
    scored.update({f"polygon_{i}": poly for i, poly in enumerate(polys)})
    scored["contrast"] = chi
    for view, group in groups.items():
        scored.update(map_descriptors(view, group))
    np.savez_compressed(LEGAL / (ident + ".partial.npz"), **legal)
    np.savez_compressed(SEALED / (ident + ".partial.npz"), **scored)
    (SEALED / (ident + ".partial.npz")).replace(SEALED / (ident + ".npz"))
    (LEGAL / (ident + ".partial.npz")).replace(LEGAL / (ident + ".npz"))
    meta = {"id": ident, "seed": int(seed), "coarse": coarse_stats, "fine": fine_stats,
            "wall": perf_counter()-now}
    (SEALED / (ident + ".json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(ident, "legal and private packets frozen", f"{meta['wall']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    LEGAL.mkdir(parents=True, exist_ok=True)
    SEALED.mkdir(parents=True, exist_ok=True)
    receipt = BASE / "te_design.json"
    if receipt.exists():
        choice = json.loads(receipt.read_text())["chosen"]
    else:
        choice, evidence = choose_oed()
        receipt.write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
        print("Frozen acquisition", evidence, flush=True)
    seed_path = SEALED / "seeds.json"
    if seed_path.exists():
        seeds = json.loads(seed_path.read_text())
    else:
        seeds = np.random.SeedSequence().generate_state(len(IDS), dtype="uint64").tolist()
        seed_path.write_text(json.dumps(seeds))
    missing = [(i, seed, choice) for i, seed in enumerate(seeds) if not (LEGAL / (IDS[i]+".npz")).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(create, missing))


if __name__ == "__main__":
    main()
