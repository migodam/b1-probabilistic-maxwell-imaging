"""Generate independent full-wave TM cases with sealed fine-grid material."""
from __future__ import annotations

import argparse
from math import pi
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import ConvexHull, distance
from scipy.special import hankel1, jv

from part1_io import (PARENT, OPERATOR_FIELDS, OBSERVATION_FIELDS, save_npz,
                      read_json, write_json)
from campaign_inputs import SCHEMA, _kernel
from synthetic_forward import fine_prediction, FineUnqualified
from fine_fallback import support_lu_cpu

FAMILIES = ("nested_rings", "open_cavity", "asymmetric_multiply_connected",
            "heterogeneous_cluster", "closely_coupled_bodies")
WAVELENGTHS = (2.0, 2.7, 3.5, 4.0)
SEEDS = {"development": 611208867, "primary": 611126291}
VIEWS = (("full10", False, .10), ("full20", False, .20), ("half10", True, .10))
CONTRAST = (3.10, 3.91, 4.75, 5.58, 6.38)
DEVELOPMENT = ((.96, 3.2, 24, 64), (1.067405, 6.0, 24, 64),
               (2., 4.4, 32, 96), (2.7, 5.1, 32, 96),
               (3.5, 6.25, 48, 128), (4., 5.95, 48, 128),
               (5.337026, 4.8, 48, 128))


def axes(side):
    return (np.arange(side, dtype=float) + .5) / side - .5


def coordinates(side):
    return np.stack(np.meshgrid(axes(side), axes(side), indexing="xy"), axis=-1).reshape(-1, 2)


def ellipse(x, y, *, xc, yc, a, b, angle=0.):
    c, s = np.cos(angle), np.sin(angle)
    u, v = x - xc, y - yc
    return ((c*u + s*v) / a)**2 + ((-s*u + c*v) / b)**2


def nested_rings(x, y, p):
    radius = np.sqrt((x/.63)**2 + (y/(.41+.08*p[0]))**2)
    outside = (radius >= .68+.055*p[1]) & (radius < .91+.075*p[2])
    inside = (radius >= .23+.055*p[3]) & (radius < .42+.045*p[4])
    return outside + (.70+.27*p[5])*inside


def open_cavity(x, y, p):
    outer = (abs(x)/(.58+.08*p[0]))**4 + (abs(y)/(.37+.07*p[1]))**4 < 1
    void = ellipse(x, y, xc=.11+.09*p[2], yc=.05*p[3], a=.36+.08*p[4],
                   b=.23+.07*p[5]) < 1
    slit = (x > .16) & (np.abs(y-.18*x+.08*p[6]) < .064+.07*p[7])
    return (outer & ~(void | slit)).astype(float)


def asymmetric_multiply_connected(x, y, p):
    radius = ellipse(x, y, xc=.02, yc=-.13, a=.46+.07*p[0], b=.35+.05*p[1])
    void = ellipse(x, y, xc=-.08+.15*p[2], yc=-.12+.07*p[3],
                   a=.24+.055*p[4], b=.15+.05*p[5]) < 1
    left = ellipse(x, y, xc=-.29-.04*p[6], yc=.31+.06*p[7], a=.15, b=.13, angle=p[8]) < 1
    right = ellipse(x, y, xc=.26+.07*p[9], yc=.32, a=.16, b=.12+.05*p[10],
                    angle=p[11]) < 1
    return np.maximum(np.maximum((radius < 1) & ~void, (.71+.22*p[12])*left), right)


def heterogeneous_cluster(x, y, p):
    a = ellipse(x, y, xc=-.26, yc=.04, a=.34, b=.25+.04*p[0], angle=-.32+.4*p[1])
    b = ellipse(x, y, xc=.09+.14*p[2], yc=.15+.07*p[3], a=.37, b=.18+.05*p[4], angle=-.43)
    c = ellipse(x, y, xc=.26+.07*p[5], yc=-.19, a=.23, b=.22, angle=.41)
    d = ellipse(x, y, xc=-.14, yc=-.23-.07*p[6], a=.27, b=.14, angle=-.35)
    return np.maximum.reduce(((a < 1)*(.55+.17*p[7]+.22*(1-np.minimum(a,1))),
                              (b < 1)*(.30+.27*p[8]), (c < 1).astype(float),
                              (d < 1)*(.33+.25*p[9])))


def closely_coupled_bodies(x, y, p):
    gap = .024+.034*p[0]
    a = ellipse(x, y, xc=-.29-gap/2, yc=.07*p[1], a=.29, b=.30+.07*p[2])
    b = ellipse(x, y, xc=.25+gap/2, yc=.02-.08*p[3], a=.25, b=.26+.05*p[4])
    c = ellipse(x, y, xc=.04+.06*p[5], yc=.368+.05*p[6],
                a=.17, b=.13+.015*p[7], angle=p[8])
    return np.maximum.reduce(((a < 1).astype(float), (b < 1)*(.65+.28*p[9]),
                              (c < 1)*(.45+.34*p[10])))


SHAPES = (nested_rings, open_cavity, asymmetric_multiply_connected,
          heterogeneous_cluster, closely_coupled_bodies)


def support_bounds(points):
    hull = points[ConvexHull(points).vertices]
    return float(distance.pdist(hull).max()), np.ptp(hull, axis=0), (hull.max(axis=0)+hull.min(axis=0))*.5


def geometry(role, index):
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS[role], index, 17]))
    family = index % len(FAMILIES)
    params = rng.uniform(0., 1., 16)
    angle = np.deg2rad(40.+rng.uniform(-15., 15.)+180.*(index%2))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    raw = coordinates(640)*1.6
    support = SHAPES[family](*raw.T, params) > 0
    diameter, extent, middle = support_bounds(raw[support] @ rotation.T)
    scale = .9985 / diameter
    shift = rng.uniform(-.65, .65, 2) * np.maximum((1 - extent*scale)/2 - .018, 0.)
    if role == "primary":
        group = index//5
        z = WAVELENGTHS[group]
        target = CONTRAST[(family+2*group)%5] + rng.uniform(-.045, .045)
        coarse, fine = (32, 128) if group < 2 else (48, 160)
    else:
        z, target, coarse, fine = DEVELOPMENT[index]
    public = dict(electrical=z, coarse=coarse, fine=fine,
                  rotation_deg=float(rng.uniform(-22.,22.)), target_roi_length=1.)
    private = dict(family=FAMILIES[family], shape_parameters=params.tolist(),
                   target_peak=target, target_diameter=.9985,
                   shape_rotation_deg=float(np.rad2deg(angle)),
                   spatial_scale=scale, middle=middle.tolist(), shift=shift.tolist(),
                   seed=[SEEDS[role], index, 17])
    return public, private


def material(side, private, subdivisions):
    angle = np.deg2rad(private["shape_rotation_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shift = np.asarray(private["shift"])
    middle = np.asarray(private["middle"])
    recipe = SHAPES[FAMILIES.index(private["family"])]
    centers = coordinates(side)
    scale = private["spatial_scale"]
    out = np.zeros(len(centers))
    offsets = coordinates(subdivisions)/side
    params = np.asarray(private["shape_parameters"])
    for offset in offsets:
        original = ((centers+offset-shift)/scale + middle) @ rotation
        out += recipe(*original.T, params)
    return out * private["target_peak"] / subdivisions**2


def acquisition(side, z, tx_angles, rx_angles):
    r = 1 / (side*np.sqrt(pi))
    k = 2*pi*z
    grid = coordinates(side)
    tx = np.column_stack((np.cos(tx_angles), np.sin(tx_angles)))
    rx = 1.75*np.column_stack((np.cos(rx_angles), np.sin(rx_angles)))
    B = np.exp(-1j*k*(grid@tx.T))
    S = .5j*pi*k*r*jv(1, k*r)*hankel1(0, k*np.linalg.norm(rx[:,None]-grid[None,:], axis=2))
    return B, S, np.ones((len(rx),len(tx)), dtype=bool), grid, r, k


def store_view(folder, key, oid, role, cfg, physics, y, id_arrays, level, abs_noise):
    B, S, mask, grid, r, k = physics
    src, rx = id_arrays
    entry = f"{oid}_{'half' if len(rx)==20 else 'full'}"
    operator = folder/"operators"/f"{entry}.npz"
    shape = (cfg["coarse"],)*2
    if not operator.exists():
        data = dict(S=S, centers=grid, kernel0=_kernel(grid, shape, r, k),
                    shape=np.asarray(shape), k0=np.asarray(k), radius=np.asarray(r))
        assert set(data) == set(OPERATOR_FIELDS)
        save_npz(operator, **data)
    arrays = dict(B=B, Y=y, mask=mask, source_ids=src, receiver_ids=rx,
                  m_init=np.zeros(B.shape[0]))
    assert set(arrays) == set(OBSERVATION_FIELDS)
    save_npz(folder/"observations"/f"{key}.npz", **arrays)
    return dict(operator_id=entry, object_id=oid, case_id=oid, suite=role, cohort=role,
                shape=list(shape), lower=0., upper=20., delta=abs_noise, measured=False,
                tx=B.shape[1], rx=S.shape[0], channels=int(mask.sum()),
                metadata=dict(noise_relative=level, provenance="part1_independent_fine_TM",
                              fine_side=cfg["fine"], aperture="half" if len(rx)==20 else "full",
                              normalized_roi_L=1., source_wave="plane_wave",
                              receiver_radius_roi=1.75))


def generate_one(role, index, out, device):
    start, cpu = perf_counter(), process_time()
    oid = f"va1_{'hold' if role=='primary' else 'dev'}_{index:03}"
    cfg, recipe = geometry(role, index)
    out_online = out/"online"
    out_private = out/"sealed"
    out_private.mkdir(parents=True, exist_ok=True)
    out_online.mkdir(parents=True, exist_ok=True)
    receipt = out_online/"completion"/(oid+".json")
    if receipt.is_file():
        done = read_json(receipt)
        for obs, meta in done["observations"].items():
            if not (out_online/"observations"/(obs+".npz")).is_file() or not (
                    out_online/"operators"/(meta["operator_id"]+".npz")).is_file():
                raise RuntimeError(f"Incomplete resume files for {obs}")
        if not (out_private/f"{oid}.npz").is_file():
            raise RuntimeError(f"Incomplete sealed forward files for {oid}")
        return done
    z, coarse, fine = (cfg[name] for name in ("electrical", "coarse", "fine"))
    angle = np.deg2rad(cfg["rotation_deg"])
    tx = angle + np.arange(20)*2*pi/20
    rx = angle + .031 + np.arange(40)*2*pi/40
    tx_held = angle + .117 + np.arange(8)*2*pi/8
    rx_held = angle + .082 + np.arange(16)*2*pi/16
    fullfine = acquisition(fine, z, np.r_[tx,tx_held], np.r_[rx,rx_held])
    exact = material(fine, recipe, 3)
    target = material(coarse, recipe, 6)
    failed = out_online/"failures"/f"{oid}.json"
    if failed.is_file() or np.count_nonzero(exact) > 12000:
        print(f"{oid} original CPU support-LU recovery; identical fine-grid equation", flush=True)
        clean_current, cost = support_lu_cpu(exact, fullfine)
        if failed.is_file():
            cost["retained_original_failed_attempt"] = read_json(failed)
    else:
        try:
            clean_current, cost = fine_prediction(exact, fullfine, device, return_current=True)
        except FineUnqualified as error:
            write_json(failed, error.receipt)
            clean_current, cost = support_lu_cpu(exact, fullfine)
            cost["retained_original_failed_attempt"] = error.receipt
    fine_b, fine_s, _, fine_grid, _, _ = fullfine
    source_loading = np.linalg.norm(clean_current-exact[:,None]*fine_b)/np.linalg.norm(exact[:,None]*fine_b)
    clean = fine_s @ clean_current
    born = fine_s @ (exact[:,None]*fine_b)
    dominant = exact > .03*recipe["target_peak"]
    diameter, extent, _ = support_bounds(fine_grid[dominant])
    write_json(out_private/f"{oid}.json", dict(object_id=oid, recipe=recipe, design=cfg,
        actual_peak_fine=float(exact.max()), actual_peak_coarse=float(target.max()),
        fine_support_diameter=float(diameter), fine_support_diameter_in_wavelengths=float(z*diameter),
        fine_support_xy_extents=extent.tolist(), fine_support_cells=int(dominant.sum()),
        relative_induced_current_departure_born=float(source_loading),
        relative_field_departure_born=float(np.linalg.norm((clean-born)[:40,:20])/np.linalg.norm(clean[:40,:20])),
        fine_solve=cost))
    coarse_held = acquisition(coarse, z, tx_held, rx_held)
    save_npz(out_private/f"{oid}.npz", material_fine=exact.reshape(fine,fine),
             material_coarse=target.reshape(coarse,coarse), training_clean=clean[:40,:20],
             held_y=clean[40:,20:], held_s=coarse_held[1], held_b=coarse_held[0],
             held_tx_angles=tx_held, held_rx_angles=rx_held)
    noise_rng = np.random.default_rng(np.random.SeedSequence([SEEDS[role], index, 41]))
    noise = noise_rng.standard_normal((40,20))+1j*noise_rng.standard_normal((40,20))
    observations = {}
    views = VIEWS if role=="primary" else (VIEWS[0 if index%2==0 else 2],)
    for name, half, level in views:
        tx_i = np.arange(10 if half else 20)
        rx_i = np.arange(20 if half else 40)
        sub = np.ix_(rx_i, tx_i)
        small = clean[sub]
        abs_noise = level*float(np.linalg.norm(small))
        y = small + abs_noise*noise[sub]/np.linalg.norm(noise[sub])
        physics = acquisition(coarse, z, tx[tx_i], rx[rx_i])
        key = f"{oid}__{name}"
        observations[key] = store_view(out_online, key, oid, role, cfg, physics, y,
                                       (tx_i,rx_i), level, abs_noise)
    row = dict(object_id=oid, observations=observations, wall_s=perf_counter()-start,
               cpu_s=process_time()-cpu, original_forward=cost, public_design=cfg)
    write_json(receipt, row)
    print(f"{oid} {z:.3f}λ grid {fine}²→{coarse}², forward {cost['wall_s']:.2f}s", flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=SEEDS)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    count = 20 if args.role=="primary" else len(DEVELOPMENT)
    rows = [generate_one(args.role, i, args.output, args.device) for i in range(count)]
    observations = {key: meta for row in rows for key, meta in row["observations"].items()}
    bundle = dict(schema=SCHEMA, role=args.role, ids=list(observations), observations=observations)
    write_json(args.output/"online/manifest.json", bundle)
    print(f"Generated {len(rows)} independent materials and {len(observations)} observations", flush=True)


if __name__ == "__main__":
    main()
