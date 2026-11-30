"""Generate independent crossed-grid TM data using qualified original-state solves."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from math import pi, sqrt
import os
from pathlib import Path
import platform
import sys
import time
import traceback

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import fft, linalg, sparse
from scipy.sparse.linalg import LinearOperator, gcrotmk, gmres, splu
from scipy.special import hankel1, jv
from threadpoolctl import threadpool_limits

from inputs import DATA, HERE, NOISE_LEVELS, PUBLIC_KEYS, public_path
from generation_dependencies import FFTGreen, _atomic_json, _atomic_npz, _kernel

ENTROPY = 20261130076193
RTOL = 1e-8
GRIDS = {4: (64, 40, 48, 12), 6: (96, 56, 64, 16), 8: (128, 76, 80, 20)}
FAMILIES = ("three_disconnected_ellipses", "closed_elliptic_annulus", "extended_elbow",
            "two_contrast_blocks", "two_disconnected_rings", "connected_wide_bent_bar")
PILOT = ((4, 0, 2.5), (4, 1, 3.6), (6, 2, 4.4), (6, 3, 5.0))
CONFIRMATION = (
    (4, 0, 2.5), (4, 1, 3.1), (4, 2, 3.8), (4, 3, 4.4), (4, 4, 5.0),
    (6, 1, 2.5), (6, 2, 3.2), (6, 3, 3.8), (6, 4, 4.5), (6, 5, 5.0),
    (8, 2, 2.5), (8, 4, 3.0), (8, 0, 3.6), (8, 1, 4.0), (8, 3, 4.6), (8, 5, 5.0),
)


def specs():
    cases = []
    for role, plan in (("pilot", PILOT), ("confirmation", CONFIRMATION)):
        code = "P" if role == "pilot" else "C"
        for index, (electrical, family, peak) in enumerate(plan, 1):
            side, nt, nr, nh = GRIDS[electrical]
            object_id = f"B_{code}{index:02d}"
            cases.append(dict(object_id=object_id, role=role, index=index,
                              electrical=electrical, coarse=side, fine=2 * side,
                              family=family, peak=peak, tx=nt, rx=nr, hold=nh))
    return cases


def grid(side, shift=(0., 0.)):
    axis = (np.arange(side) + .5) / side - .5
    y, x = np.meshgrid(axis + shift[1] / side, axis + shift[0] / side, indexing="ij")
    return np.c_[x.ravel(), y.ravel()]


def ellipse(x, y, cx, cy, rx, ry):
    return ((x - cx) / rx)**2 + ((y - cy) / ry)**2 < 1


def capsule(x, y, start, end, radius):
    vx, vy = end[0] - start[0], end[1] - start[1]
    t = np.clip(((x - start[0]) * vx + (y - start[1]) * vy) / (vx * vx + vy * vy), 0., 1.)
    return (x - start[0] - t * vx)**2 + (y - start[1] - t * vy)**2 <= radius**2


def shape_fields(x, y, family, peak):
    if family == 0:
        return np.maximum.reduce([
            peak * ellipse(x, y, -.224, .174, .132, .116),
            max(2.5, .83 * peak) * ellipse(x, y, .219, .168, .129, .149),
            max(2.5, .74 * peak) * ellipse(x, y, .020, -.214, .156, .112),
        ])
    if family == 1:
        return peak * (ellipse(x, y, 0., 0., .299, .252) &
                       ~ellipse(x, y, .025, -.019, .190, .153))
    if family == 2:
        long_leg = capsule(x, y, (-.32, -.19), (.17, -.19), .068)
        short_leg = capsule(x, y, (.17, -.19), (.285, .245), .084)
        nose = ellipse(x, y, -.24, -.17, .134, .085)
        return peak * (long_leg | short_leg | nose)
    if family == 3:
        first = (np.abs(x + .18) < .142) & (np.abs(y - .08) < .177)
        second = (np.abs(x - .144) < .119) & (np.abs(y + .049) < .158)
        return np.maximum(peak * first, max(2.5, .61 * peak) * second)
    if family == 4:
        a = ellipse(x, y, -.214, .081, .161, .153) & ~ellipse(x, y, -.229, .095, .087, .081)
        b = ellipse(x, y, .193, -.119, .143, .166) & ~ellipse(x, y, .184, -.116, .071, .095)
        return np.maximum(peak * a, max(2.5, .82 * peak) * b)
    shape = capsule(x, y, (-.31, .135), (-.045, -.145), .088)
    shape |= capsule(x, y, (-.045, -.145), (.267, .110), .076)
    shape |= ellipse(x, y, .245, .107, .122, .113)
    return peak * shape


def material_parameters(spec):
    seed = [ENTROPY, 101 if spec["role"] == "pilot" else 701, spec["index"]]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return dict(seed=seed, rotation=float(rng.uniform(-.65, .65)),
                translation=rng.uniform(-.022, .022, 2).tolist(),
                stretches=rng.uniform(.92, 1.05, 2).tolist())


def sample_material(points, side, spec, parameters, samples):
    angle = parameters["rotation"]
    c, s = np.cos(angle), np.sin(angle)
    scale = np.asarray(parameters["stretches"])
    q = ((np.arange(samples) + .5) / samples - .5) / side
    m = np.zeros(len(points))
    for dy in q:
        for dx in q:
            u, v = (points + (dx, dy) - parameters["translation"]).T
            x, y = (c * u + s * v) / scale[0], (-s * u + c * v) / scale[1]
            m += shape_fields(x, y, spec["family"], spec["peak"])
    m /= samples**2
    if np.max(abs(points[m > 0])) > .49:
        raise ValueError("Material touches the nominal ROI edge")
    return m


def circles(angles):
    return np.c_[np.cos(angles), np.sin(angles)]


def port_geometry(spec):
    nt, nr, nh = [spec[k] for k in ("tx", "rx", "hold")]
    tx = np.arange(nt) * (2 * pi / nt)
    rx = (np.arange(nr) + .375) * (2 * pi / nr)
    htx = (np.floor(np.arange(nh) * nt / nh) + .5) * (2 * pi / nt)
    hrx = (np.floor(np.arange(nh) * nr / nh) + .875) * (2 * pi / nr)
    return tx, 1.8 * circles(rx), htx, 1.8 * circles(hrx)


def incident(points, k, angles):
    return np.exp(1j * k * (points @ circles(angles).T))


def receive(points, k, radius, receivers):
    d = np.linalg.norm(receivers[:, None] - points[None], axis=2)
    return .5j * pi * k * radius * jv(1, k * radius) * hankel1(0, k * d)


def original_state(m, points, k, radius, angles):
    """Exact contrast-current system, evaluated on its full declared lattice."""
    start, cpu = time.perf_counter(), time.process_time()
    side = int(round(sqrt(len(points))))
    kernel = _kernel(points, (side, side), radius, k)
    counts = Counter()
    green = FFTGreen(kernel, (side, side), counts)
    field = incident(points, k, angles)
    rhs = m[:, None] * field
    active = np.flatnonzero(m)
    norms = np.linalg.norm(rhs, axis=0)
    current = np.zeros_like(rhs)
    attempts = []
    if len(active) <= 2100:
        rr, cc = np.divmod(active, side)
        matrix = np.empty((len(active), len(active)), dtype=complex)
        for a in range(0, len(active), 128):
            rows = slice(a, a + 128)
            values = kernel[(rr[rows, None] - rr) % kernel.shape[0],
                            (cc[rows, None] - cc) % kernel.shape[1]]
            matrix[rows] = -m[active[rows], None] * values
        matrix.flat[::len(active) + 1] += 1.
        fac = linalg.lu_factor(matrix, overwrite_a=True, check_finite=False)
        current[active] = linalg.lu_solve(fac, rhs[active], check_finite=False)
        counts.update(dense_support_lu=1, dense_support_lu_rhs=rhs.shape[1])
        attempts.append(dict(method="support_dense_lu_complex128", sources=rhs.shape[1]))
    else:
        # Removing only identically zero contrast outside a square crop is exact.
        # Leave a small air skirt for the finite-difference inverse's boundary.
        iy, ix = np.divmod(active, side)
        crop_side = min(side, max(np.ptp(iy), np.ptp(ix)) + 1 + 8)
        y0 = int(np.clip((iy.min() + iy.max() + 1 - crop_side) // 2, 0, side - crop_side))
        x0 = int(np.clip((ix.min() + ix.max() + 1 - crop_side) // 2, 0, side - crop_side))
        ids = np.arange(side * side).reshape(side, side)[y0:y0+crop_side, x0:x0+crop_side].ravel()
        assert np.count_nonzero(m[ids]) == len(active)
        shape = (crop_side,) * 2
        crop_green = FFTGreen(_kernel(points[ids], shape, radius, k), shape, counts)
        mc = m[ids]
        support = np.flatnonzero(mc)
        full_b = rhs[ids]
        h = 1. / side
        a = 1. / (crop_side * h)
        diagonal = -2. * np.ones(crop_side)
        diagonal[[0, -1]] = -1.
        ones = np.ones(crop_side - 1)
        second = sparse.diags((ones, diagonal, ones), (-1, 0, 1), format="csc") / h**2
        fourth = second - h**2 * (second @ second) / 12
        lap = sparse.kronsum(fourth, fourth, format="csc")
        impedance = np.zeros(shape)
        impedance[[0, -1], :] += k / h
        impedance[:, [0, -1]] += k / h
        l0 = (lap + sparse.diags((k + 1j * a)**2 + 1j * impedance.ravel(), format="csc")).tocsc()
        response = (pi * radius**2 / h**2) * (2 * jv(1, k * radius) / (k * radius)) * k**2
        factor = splu((l0 + sparse.diags(response * mc, format="csc")).tocsc())
        counts.update(shifted_sparse_lu=1, shifted_sparse_factor_nonzeros=factor.L.nnz + factor.U.nnz)
        zeros = np.zeros(len(mc), dtype=complex)

        def embed(z):
            zeros[support] = z
            return zeros

        def action(z):
            propagated = crop_green.apply(embed(z))[support]
            return z - mc[support] * propagated

        def pc(z):
            counts["shifted_sparse_lu_rhs"] += 1
            return (l0 @ factor.solve(embed(z)))[support]

        n = len(support)
        operator = LinearOperator((n, n), matvec=action, dtype=complex)
        preconditioned = LinearOperator((n, n), matvec=lambda z: action(pc(z)), dtype=complex)
        recycled = []
        for source, original in enumerate(full_b.T):
            b = original[support]
            steps = [0]
            def count(_):
                steps[0] += 1
            z, flag = gcrotmk(preconditioned, b, rtol=RTOL * .1, atol=0., m=24, k=8,
                              maxiter=20, CU=recycled, callback=count)
            value = pc(z)
            residual = np.linalg.norm(action(value) - b) / norms[source]
            attempts.append(dict(source=source, method="right_shifted_helmholtz_gcrotmk", outer=steps[0],
                                 info=int(flag), original_relative_residual=float(residual)))
            if not np.isfinite(residual) or residual > RTOL:
                z, flag = gmres(preconditioned, b, x0=z, rtol=RTOL * .1, atol=0.,
                                restart=64, maxiter=16, callback=count, callback_type="pr_norm")
                value = pc(z)
                residual = np.linalg.norm(action(value) - b) / norms[source]
                attempts.append(dict(source=source, method="right_shifted_helmholtz_gmres", info=int(flag),
                                     original_relative_residual=float(residual)))
            current[ids[support], source] = value
        counts["crop_cells"] = len(ids)
    errors = np.empty(rhs.shape[1])
    for first in range(0, len(angles), 4):
        sl = slice(first, first + 4)
        error = current[:, sl] - m[:, None] * (field[:, sl] + green.apply(current[:, sl]))
        errors[sl] = np.linalg.norm(error, axis=0) / norms[sl]
    receipt = dict(wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
                   source_count=len(angles), active_cells=len(active), full_grid_side=side,
                   max_relative_residual=float(np.max(errors)), per_source_relative_residual=errors.tolist(),
                   qualified=bool(np.isfinite(errors).all() and np.max(errors) <= RTOL),
                   attempts=attempts, counts=dict(counts))
    return current[active], active, receipt


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _metadata(spec):
    e = spec["electrical"]
    return dict(object_id=spec["object_id"], role=spec["role"], coarse=spec["coarse"], fine=spec["fine"],
                k0=2*pi*e, electrical=e, roi_width=1., lengths_unit="ROI width",
                physics="lossless 2D scalar TM in air; outgoing Hankel-1 discrete equal-area disks",
                tx=spec["tx"], rx=spec["rx"], receiver_radius=1.8, background_contrast=0.,
                nyquist_reference_2ka=2*sqrt(2)*pi*e, nyquist_radius=1/sqrt(2),
                noise="same circular complex Gaussian direction rescaled across levels",
                author="Inv_SLAM Track B, 2026-11-30", exposure="new independently synthesized material")


def output_files(data, object_id):
    return (data / "paired" / (object_id + ".npz"), data / "truth" / (object_id + ".npz"),
            data / "heldout" / (object_id + ".npz"), data / "forward" / (object_id + ".json"))


def publish_views(data, object_id, paired):
    """Do not give a solver both noise views, which would reveal the clean mean."""
    with np.load(paired, allow_pickle=False) as z:
        if set(z.files) != PUBLIC_KEYS | {"noise_levels"} or not np.array_equal(z["noise_levels"], NOISE_LEVELS):
            raise ValueError(f"Unexpected fields in paired generator archive {paired}")
        meta = json.loads(z["metadata"].item())
        geometry = {key: z[key] for key in PUBLIC_KEYS - {"metadata", "Y", "delta"}}
        y, delta = z["Y"], z["delta"]
        for index, noise in enumerate(NOISE_LEVELS):
            path = public_path(object_id, noise, data)
            view = dict(meta, observation_id=path.stem, noise_level=noise)
            if not path.exists():
                _atomic_npz(path, **geometry, Y=y[index], delta=delta[index],
                            metadata=np.asarray(json.dumps(view)))
            yield path


def generate_one(data, spec):
    object_id = spec["object_id"]
    paths = output_files(data, object_id)
    if all(path.exists() for path in paths):
        list(publish_views(data, object_id, paths[0]))
        return object_id, "CACHED"
    wall, cpu = time.perf_counter(), time.process_time()
    receipt = dict(object_id=object_id, role=spec["role"], host=platform.node(), threads_per_worker=1)
    try:
        with threadpool_limits(limits=1):
            coarse, fine = spec["coarse"], spec["fine"]
            cxy, fxy = grid(coarse), grid(fine, shift=(1/3, -.25))
            parameters = material_parameters(spec)
            mc = sample_material(cxy, coarse, spec, parameters, 5)
            mf = sample_material(fxy, fine, spec, parameters, 3)
            metadata = _metadata(spec)
            k = metadata["k0"]
            rf, rc = 1. / (fine * sqrt(pi)), 1. / (coarse * sqrt(pi))
            tx, rx, htx, hrx = port_geometry(spec)
            all_tx, all_rx = np.r_[tx, htx], np.r_[rx, hrx]
            jf, active, receipt["fine"] = original_state(mf, fxy, k, rf, all_tx)
            if not receipt["fine"]["qualified"]:
                raise RuntimeError("Fine solve did not qualify")
            fine_field = receive(fxy[active], k, rf, all_rx) @ jf
            nt, nr = len(tx), len(rx)
            clean = fine_field[:nr, :nt]
            jc, active, receipt["coarse_reference"] = original_state(mc, cxy, k, rc, all_tx)
            if not receipt["coarse_reference"]["qualified"]:
                raise RuntimeError("Coarse truth solve did not qualify")
            coarse_field = receive(cxy[active], k, rc, all_rx) @ jc
            gap = np.linalg.norm(coarse_field[:nr, :nt] - clean) / np.linalg.norm(clean)
            limits = np.array(NOISE_LEVELS) * np.linalg.norm(clean)
            seed = [*parameters["seed"], 19_879]
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            direction = rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
            direction /= np.linalg.norm(direction)
            y = clean + limits[:, None, None] * direction
            online = dict(B=incident(cxy, k, tx), S=receive(cxy, k, rc, rx), Y=y,
                          mask=np.ones_like(clean, dtype=bool), centers=cxy, radius=rc, k0=k,
                          delta=limits, noise_levels=np.array(NOISE_LEVELS), tx_angles=tx, rx_points=rx,
                          metadata=np.asarray(json.dumps(metadata)))
            assert set(online) == PUBLIC_KEYS | {"noise_levels"}
            provenance = dict(parameters, noise_seed=seed, shape_family=FAMILIES[spec["family"]],
                              chi_peak=spec["peak"], fine_shift_in_grid_pitch=[1/3, -.25],
                              fine_cell_quadrature=3, coarse_cell_quadrature=5)
            private = dict(material=mc, support=mc > 0, material_fine=mf, centers_fine=fxy,
                           Y_clean=clean, Y_coarse_truth=coarse_field[:nr, :nt],
                           relative_grid_gap=gap, provenance=np.asarray(json.dumps(provenance)))
            held = dict(B_held=incident(cxy, k, htx), S_held=receive(cxy, k, rc, hrx),
                        Y_held_tx=fine_field[:nr, nt:], Y_held_rx=fine_field[nr:, :nt],
                        Y_held_both=fine_field[nr:, nt:], tx_angles_held=htx, rx_points_held=hrx,
                        Y_coarse_tx=coarse_field[:nr, nt:], Y_coarse_rx=coarse_field[nr:, :nt])
            for path, payload in zip(paths[:3], (online, private, held), strict=True):
                _atomic_npz(path, **payload)
            public = list(publish_views(data, object_id, paths[0]))
            receipt.update(status="QUALIFIED", wall_s=time.perf_counter()-wall,
                           cpu_s=time.process_time()-cpu, relative_grid_gap=float(gap),
                           artifacts={path.parent.name: digest(path) for path in paths[:3]},
                           public_archive_sha256={path.name: digest(path) for path in public})
            _atomic_json(paths[-1], receipt)
            return object_id, "QUALIFIED"
    except Exception:
        receipt.update(status="FAILED", wall_s=time.perf_counter()-wall,
                       cpu_s=time.process_time()-cpu, traceback=traceback.format_exc())
        target = data / "failures" / f"{object_id}__{time.time_ns()}.json"
        _atomic_json(target, receipt)
        return object_id, "FAILED"


def freeze_registry(data):
    roster = {}
    for spec in specs():
        meta = _metadata(spec)
        object_id = spec["object_id"]
        assert min(spec["tx"], spec["rx"]) > meta["nyquist_reference_2ka"]
        observations = [public_path(object_id, noise, data) for noise in NOISE_LEVELS]
        roster[object_id] = dict(meta, observations=[path.stem for path in observations],
                                 public_files={str(noise): str(path.relative_to(data)) for noise, path in
                                               zip(NOISE_LEVELS, observations, strict=True)},
                                 independent_unit=object_id, source="new crossed-grid generator")
    registry = dict(version=2, meaning="One object is one independent material. Noise levels are paired. "
                                       "Present exactly one public file to a solver invocation.",
                    observation_gap="Existing pressure pool was sparse 12x24, reused geometries, "
                                    "and lacked independent ×2 fine references at 64/96/128 inverse grids.",
                    objects=roster)
    path = data / "registry.json"
    if path.exists() and json.loads(path.read_text()) != registry:
        old = json.loads(path.read_text())
        if old.get("version") != 1 or old["objects"].keys() != roster.keys():
            raise RuntimeError("Existing Track B registry differs")
        path.replace(data / "registry_pair_bundle_v1.json")
    if not path.exists():
        _atomic_json(path, registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("pilot", "confirmation", "all"), default="all")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    data = args.data.resolve()
    if not data.is_relative_to(HERE):
        raise ValueError("Track B outputs must stay inside this track")
    freeze_registry(data)
    for part in ("paired", "truth", "heldout", "forward", "failures"):
        (data / part).mkdir(exist_ok=True, mode=0o700)
    for spec in specs():
        opaque_id = spec["object_id"]
        old = data / "online" / (opaque_id + ".npz")
        target = data / "paired" / old.name
        if old.is_file() and not target.exists():
            old.replace(target)
    plan = [spec for spec in specs() if args.part in ("all", spec["role"])]
    if args.ids:
        plan = [spec for spec in plan if spec["object_id"] in args.ids]
        if len(plan) != len(set(args.ids)):
            raise ValueError("Unknown or out-of-part object ID")
    print(json.dumps(dict(event="start", count=len(plan), workers=args.workers, host=platform.node())), flush=True)
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(generate_one, data, spec) for spec in plan]
        for future in as_completed(futures):
            object_id, state = future.result()
            print(json.dumps(dict(object_id=object_id, status=state)), flush=True)
            if state == "FAILED":
                failed.append(object_id)
    print(json.dumps(dict(event="end", failed=failed)), flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
