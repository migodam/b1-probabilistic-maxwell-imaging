"""Freeze independent specimens, acquire on Colab, and issue paired custody packets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from shell_contract import (ARTIFACTS, FIT, FRESH, HELD, HISTORICAL, LEGAL_GROUPS, PACKET_KEYS,
                            QUERY_KEYS, REFERENCE_GATE, SIGMA, SOURCE_ARTIFACTS,
                            atomic_json, atomic_npz, packed_wave, polar_modes, read_packet)
from reference_mfs import directions, geometry, independent_response
from reference_geometry_check import angular_lipschitz, angular_mesh, gap_lower, upper

SHELL_LEVELS = ((60, 0), (86, 1), (114, 2), (148, 3), (184, 4), (216, 5))
STRESS_LEVELS = ((88, 0), (122, 1), (164, 2), (201, 3), (246, 4), (282, 5))
REFERENCE_ENV = "google_colab_t4_cpu_lapack"
MINIMUM_PAIR = 2


def star(radius, modes):
    return dict(form="star", r=float(radius), modes=np.asarray(modes).tolist())


def draw(seed, index):
    rng = np.random.default_rng(seed)
    center = rng.uniform(-.047, .047, 3).tolist()
    if index == 3:
        # Large quadrupole plus cubic/quartic terms produce a strongly varying
        # radius and curvature while remaining a smooth rounded stress particle.
        shape = np.array([.122, -.077, .053, -.046, .033, .116, .040, -.046,
                          .023, -.022, .024, -.016, .019, .020]) + rng.normal(0, .0045, 14)
        return dict(kind="stress_smooth", center=center, surfaces=[star(rng.uniform(.151, .163), shape)],
                    epsilon=[[float(rng.uniform(8.6, 9.8)), float(rng.uniform(.075, .12))]])
    outer = np.asarray(((.042,-.046,.032,.009,-.033,.028),
                        (-.047,.028,.031,-.041,.018,.033),
                        (.029,.038,-.027,.026,.032,.050))[index]) + rng.normal(0, .011, 6)
    outer = np.r_[outer, rng.normal(0, .011, 8)]
    shift = np.asarray(((-.031,.033,.023,-.025,.018,.020),
                        (.034,-.024,-.033,.039,-.026,.022),
                        (.033,.020,-.023,-.031,.029,-.019))[index]) + rng.normal(0, .009, 6)
    inner = outer + np.r_[shift, rng.normal(0, .009, 8)]
    radius = rng.uniform(.167, .184)
    outer_wall = star(radius, outer)
    inner_wall = star(radius - rng.uniform(.027, .039), inner)
    ray = directions(4096, .29)
    ro = geometry(outer_wall, ray)[0]
    ri = geometry(inner_wall, ray)[0]
    inner_wall["r"] *= min(1., float(np.min((ro - .0145) / ri)))
    return dict(kind="shell", center=center, surfaces=[outer_wall, inner_wall],
                epsilon=[[float(rng.uniform(7.8, 10.7)), float(rng.uniform(.16, .30))],
                         [float(rng.uniform(1.025, 1.24)), float(rng.uniform(.003, .024))]])


def geometry_certificate(phantom):
    walls = phantom["surfaces"]
    outer_extent = upper(walls[0]) + max(abs(np.asarray(phantom["center"])))
    if outer_extent >= .4:
        mesh = 192
        sampled = max(float(geometry(walls[0], u)[0].max()) for u in angular_mesh(mesh))
        outer_extent = (sampled + np.pi / mesh * angular_lipschitz(walls[0])
                        + max(abs(np.asarray(phantom["center"]))))
    ray = directions(8192, .63)
    radii = geometry(walls[0], ray)[0]
    receipt = dict(passive=bool(np.min(np.asarray(phantom["epsilon"])[:, 1]) >= 0),
                   roi_support_proved=bool(outer_extent < .4),
                   sampled_outer_max_to_min=float(radii.max() / radii.min()))
    if len(walls) == 2:
        lower = gap_lower(*walls, 384)
        ratio = geometry(walls[1], ray)[0] / radii
        receipt.update(nestedness_proved=bool(lower > 0),
                       minimum_wall_gap_bound_lambda=float(lower),
                       nonconformal_ratio_ptp=float(np.ptp(ratio)))
    return receipt


def freeze(root):
    vault = root / "vault"
    private = vault / "private_manifest.json"
    if private.exists():
        if not (vault / "held_geometry.json").exists():
            raise FileNotFoundError("Frozen material exists without frozen scoring geometry")
        return
    entropy = np.random.SeedSequence()
    children = entropy.spawn(2 * len(FRESH) + 1)
    seeds = {ident: child.generate_state(2, dtype=np.uint64).tolist()
             for ident, child in zip(FRESH, children[:len(FRESH)], strict=True)}
    noise = {ident: child.generate_state(2, dtype=np.uint64).tolist()
             for ident, child in zip(FRESH, children[len(FRESH):-1], strict=True)}
    materials = {ident: draw(seeds[ident], i) for i, ident in enumerate(FRESH)}
    certificates = {ident: geometry_certificate(materials[ident]) for ident in FRESH}
    for ident, receipt in certificates.items():
        if not (receipt["passive"] and receipt["roi_support_proved"]):
            raise ValueError(f"The predeclared geometry certificate failed for {ident}")
        if ident == FRESH[-1]:
            if receipt["sampled_outer_max_to_min"] < 1.4:
                raise ValueError("The sealed stress body failed the strong non-sphere prescreen")
        elif not receipt["nestedness_proved"] or receipt["nonconformal_ratio_ptp"] < .10:
            raise ValueError(f"The sealed shell failed the variable independent wall prescreen for {ident}")
    used = np.concatenate([LEGAL_GROUPS[name][1] for name in FIT])
    used = used / np.linalg.norm(used, axis=1, keepdims=True)
    rng = np.random.default_rng(children[-1])
    held = {}
    for name, ratio in zip(HELD, (1., 1.13), strict=True):
        block = []
        while len(block) < 2:
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            if np.max(abs(used @ d)) < .94:
                block.append(d.tolist())
                used = np.vstack((used, d))
        held[name] = [ratio, block]
    atomic_json(vault / "held_geometry.json", held)
    atomic_json(private, dict(ids=list(FRESH), seeds=seeds, noise=noise, materials=materials,
                              certificates=certificates, isolated_entropy=True))
    private.chmod(0o600)
    (vault / "held_geometry.json").chmod(0o600)
    print("Frozen four independent materials and two new query blocks", flush=True)


def group_batches(held):
    groups = {name: LEGAL_GROUPS[name] for name in FIT}
    groups.update({name: (ratio, np.asarray(dirs)) for name, (ratio, dirs) in held.items()})
    for ratio in sorted({f for f, _ in groups.values()}):
        names = [name for name, (f, _) in groups.items() if f == ratio]
        modes = [polar_modes(groups[name][1]) for name in names]
        tx = np.concatenate([u for u, _ in modes])
        pol = np.concatenate([p for _, p in modes])
        sizes = np.cumsum([0, *(len(u) for u, _ in modes)])
        yield ratio, [(name, groups[name][1], slice(a, b))
                      for name, a, b in zip(names, sizes[:-1], sizes[1:], strict=True)], tx, pol


def collect_frequency(root, ident, phantom, batch, reference_directory="vault/reference"):
    ratio, blocks, tx, pol = batch
    history = []
    previous = None
    plans = SHELL_LEVELS if phantom["kind"] == "shell" else STRESS_LEVELS
    directory = root / reference_directory / ident / f"{ratio:.2f}"
    for level, (poles, pattern) in enumerate(plans):
        cache = directory / f"level_{level}.npz"
        ledger = directory / f"level_{level}.json"
        if cache.exists() and ledger.exists():
            with np.load(cache, allow_pickle=False) as saved:
                waves = {key: saved[key] for key in saved.files}
            meta = json.loads(ledger.read_text())
        else:
            scattered, meta = independent_response(
                phantom["surfaces"], [complex(*a) for a in phantom["epsilon"]],
                np.asarray(phantom["center"]), ratio, tx, pol, -tx, pol, poles, pattern)
            matrices = {name: scattered[s, s] for name, _, s in blocks}
            waves = {name: packed_wave(matrix) for name, matrix in matrices.items()}
            meta["raw_reciprocity_defect"] = {
                name: float(np.linalg.norm((matrix - matrix.T)[np.triu_indices(len(matrix))])
                            / np.sqrt(len(waves[name])))
                for name, matrix in matrices.items()
            }
            atomic_npz(cache, **waves)
            atomic_json(ledger, meta)
        if previous is not None:
            differences = {name: float(np.sqrt(np.mean(abs(wave - previous[name]) ** 2)) / SIGMA)
                           for name, wave in waves.items()}
            meta["raw_wave_pair_rms_sigma"] = differences
        history.append(meta)
        if level >= MINIMUM_PAIR and (max(differences.values()) <= REFERENCE_GATE or level == len(plans) - 1):
            print(ident, ratio, "reference gate", max(differences.values()), "poles", poles, flush=True)
            return waves, previous, history
        previous = waves
    raise RuntimeError("Reference plan is missing its final comparison")


def issue_one(task):
    root, ident, phantom, noise_seed, held = task
    quality_path = root / "quality" / (ident + ".json")
    if quality_path.exists():
        return json.loads(quality_path.read_text())
    start = perf_counter()
    fit_packet, query = dict(identity=ident, sigma=SIGMA), dict(identity=ident)
    truth = dict(identity=ident, sigma=SIGMA, truth=json.dumps(phantom))
    details = {}
    pair_sigma = {}
    rng = np.random.default_rng(noise_seed)
    with threadpool_limits(limits=1):
        for batch in group_batches(held):
            ratio, blocks, _, _ = batch
            waves, previous, history = collect_frequency(root, ident, phantom, batch)
            details[str(ratio)] = history
            pair_sigma.update(history[-1]["raw_wave_pair_rms_sigma"])
            for name, dirs, _ in blocks:
                clean = waves[name]
                noise = SIGMA / np.sqrt(2) * (rng.normal(size=len(clean)) + 1j * rng.normal(size=len(clean)))
                obs = clean + noise
                design = {name + "_ratio": ratio, name + "_directions": dirs}
                truth.update(design, **{name + "_obs": obs, name + "_clean": clean,
                                       name + "_noise": noise, name + "_refcheck": previous[name]})
                if name in FIT:
                    fit_packet.update(design, **{name + "_obs": obs})
                else:
                    query.update(design)
    qualified = max(pair_sigma.values()) <= REFERENCE_GATE
    truth.update(reference_info=json.dumps(details, allow_nan=False),
                 reference_rms=json.dumps(pair_sigma, allow_nan=False))
    atomic_npz(root / "vault" / "sealed" / (ident + ".npz"), **truth)
    if qualified:
        atomic_npz(root / "online" / (ident + ".npz"), **fit_packet)
        atomic_npz(root / "query" / (ident + ".npz"), **query)
        read_packet(root / "online" / (ident + ".npz"))
        read_packet(root / "query" / (ident + ".npz"), "query")
    report = dict(id=ident, qualified=qualified, reference_rms_sigma=pair_sigma,
                  elapsed_seconds=perf_counter() - start,
                  reference_levels={ratio: levels for ratio, levels in details.items()},
                  reference_platform=REFERENCE_ENV)
    atomic_json(quality_path, report)
    return report


def historical(root):
    for ident in HISTORICAL:
        path = SOURCE_ARTIFACTS / "legal" / f"{ident}.npz"
        sealed = SOURCE_ARTIFACTS / "sealed" / f"{ident}.npz"
        with np.load(path, allow_pickle=False) as record:
            data = {key: record[key] for key in PACKET_KEYS}
        atomic_npz(root / "online" / path.name, **data)
        read_packet(root / "online" / path.name)
        # Export geometry only. Historical held fields are already exposed.
        with np.load(sealed, allow_pickle=False) as record:
            query = {key: record[key] for key in QUERY_KEYS - {"identity"}}
            query["identity"] = ident
        atomic_npz(root / "query" / path.name, **query)
        read_packet(root / "query" / path.name, "query")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "acquire-colab", "historical"))
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ids", choices=FRESH, nargs="+", default=FRESH)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.root)
        return
    if args.phase == "historical":
        historical(args.root)
        return
    if not Path("/content").is_dir() or not Path("/dev/nvidia0").exists():
        raise RuntimeError("High-order MFS acquisition belongs to an allocated Colab GPU runtime")
    private = json.loads((args.root / "vault/private_manifest.json").read_text())
    held = json.loads((args.root / "vault/held_geometry.json").read_text())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = ((args.root, ident, private["materials"][ident], private["noise"][ident], held)
                 for ident in args.ids)
        for receipt in pool.map(issue_one, tasks):
            print(receipt["id"], "qualified", receipt["qualified"], flush=True)


if __name__ == "__main__":
    main()
