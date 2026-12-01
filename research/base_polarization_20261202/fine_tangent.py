"""Cartesian material tangent of the independent fine-grid Maxwell reference.

Uses the receiver spline and discrete overlap maps of Fine at a fixed pulse
projection. Derivatives apply to the converged discrete forward map.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from acquire import CHECK, dump, obs_id, rel, save
from fine import Fine
from materials import GRIDS, NOISE, SHAPES, SIDE, Material, fixed_haar, moments, select_haar
from preflight import KINDS, spectrum, write_table


def _receiver_rows(fine, pol, xy, polarization):
    if np.any(np.abs(xy) >= fine.pml_start):
        raise ValueError("Receiver lies in PML")
    sx, sy = xy.T
    interp = CubicSpline(fine.axis, np.eye(fine.n), axis=0)
    val_x, val_y = interp(sx), interp(sy)
    if pol == "TM":
        return (val_y[:, :, None] * val_x[:, None, :]).reshape(len(xy), -1)
    dx, dy = interp(sx, 1), interp(sy, 1)
    project_x, project_y = polarization.T
    rows = (1j / fine.k) * (
        (project_x[:, None] * dy)[:, :, None] * val_x[:, None, :]
        - (project_y[:, None] * val_y)[:, :, None] * dx[:, None, :])
    return rows.reshape(len(xy), -1)


def _matrix(fine, pol, material):
    m_nodes, east, north = fine.cell_coefficients(material)
    vacuum_mass = diags(fine.mass, format="csr")
    if pol == "TM":
        perturbation = diags(fine.mass * m_nodes.ravel(), format="csr")
        matrix = fine._operator(fine.vacuum_east, fine.vacuum_north) + vacuum_mass + perturbation
    elif pol == "TE":
        matrix = fine._operator(fine.vacuum_east * east, fine.vacuum_north * north) + vacuum_mass
        perturbation = fine._operator(fine.vacuum_east * (east - 1), fine.vacuum_north * (north - 1))
    else:
        raise ValueError("Polarization must be TM or TE")
    return matrix[fine.active][:, fine.active].tocsc(), perturbation


def _overlap(fine, material_n):
    intervals = fine.overlap(fine.axis[:-1], fine.axis[1:], material_n)
    ends = np.r_[fine.axis[0], fine.mid, fine.axis[-1]]
    nodes = fine.overlap(ends[:-1], ends[1:], material_n)
    stencils = []
    for rows in (nodes, intervals):
        index = np.flatnonzero(rows.any(axis=1))
        stencil = slice(index[0], index[-1] + 1)
        stencils.append((stencil, rows[stencil]))
    return stencils


def _contract(weight, left, right, inverse_square=None):
    fine_y, fine_x, n_tx = weight.shape
    n = left.shape[0]
    left_product = (left @ weight.reshape(fine_y, fine_x * n_tx)).reshape(n, fine_x, n_tx)
    if inverse_square is not None:
        left_product *= inverse_square[:, :, None]
    both = right @ left_product.transpose(1, 0, 2).reshape(fine_x, n * n_tx)
    return both.reshape(n, n, n_tx).transpose(2, 1, 0)


def _differentiate(fine, pol, material, total, adjoint):
    n = int(np.sqrt(material.size))
    m = material.reshape(n, n)
    (nodes, b), (edges, a) = _overlap(fine, n)
    b_transpose = csr_matrix(b.T)
    n_tx, n_rx = total.shape[-1], adjoint.shape[-1]
    jac = np.empty((n_rx, n_tx, n, n), dtype=np.complex128)
    if pol == "TM":
        mass = fine.mass.reshape(fine.n, fine.n)[nodes, nodes]
        weighted_total = -mass[..., None] * total[nodes, nodes]
        dual = adjoint[nodes, nodes]
        for rx in range(n_rx):
            jac[rx] = _contract(dual[..., rx, None] * weighted_total, b_transpose, b_transpose)
        return jac.reshape(n_rx, n_tx, n**2)

    a_transpose = csr_matrix(a.T)
    east_eta_prime = 1 / (1 + m @ a.T)**2
    north_eta_prime = 1 / (1 + m.T @ a.T)**2
    east_total = fine.vacuum_east[nodes, edges, None] * np.diff(total, axis=1)[nodes, edges]
    north_total = fine.vacuum_north[edges, nodes, None] * np.diff(total, axis=0)[edges, nodes]
    east_dual = np.diff(adjoint[nodes], axis=1)[:, edges]
    north_dual = np.diff(adjoint[:, nodes], axis=0)[edges]
    # The discrete divergence form contracts as minus the product of edge
    # differences. That minus sign cancels eta'(m); the resolvent adds one.
    for rx in range(n_rx):
        east_weight = east_dual[..., rx, None] * east_total
        north_weight = north_dual[..., rx, None] * north_total
        east = _contract(east_weight, b_transpose, a_transpose, east_eta_prime)
        north = _contract(north_weight.transpose(1, 0, 2), b_transpose, a_transpose, north_eta_prime)
        jac[rx] = -east - north.transpose(0, 2, 1)
    return jac.reshape(n_rx, n_tx, n**2)


def forward_tangent(fine, pol, theta, xy, polarization, material):
    """Return scattered ports, exact complex [receiver,source,cell] derivative, and costs."""
    start, cpu_start = perf_counter(), process_time()
    matrix, perturbation = _matrix(fine, pol, material)
    phase = fine.x[..., None] * np.cos(theta) + fine.y[..., None] * np.sin(theta)
    total = np.exp(1j * fine.k * phase.reshape(-1, len(theta)))
    rhs = -(perturbation @ total)[fine.active]
    factor_start, factor_cpu = perf_counter(), process_time()
    lu = splu(matrix)
    factor_wall, factor_cpu = perf_counter() - factor_start, process_time() - factor_cpu
    scattered = lu.solve(np.asfortranarray(rhs))
    total[fine.active] += scattered
    rows = _receiver_rows(fine, pol, xy, polarization)[:, fine.active]
    y = rows @ scattered
    dual = np.zeros((fine.n**2, len(xy)), dtype=np.complex128)
    # y=R u_s, so use a transpose, with no complex conjugation.
    dual_rhs = np.asfortranarray(rows.T, dtype=np.complex128)
    dual[fine.active] = lu.solve(dual_rhs, trans="T")
    before_contraction, contraction_cpu = perf_counter(), process_time()
    jac = _differentiate(fine, pol, material, total.reshape(fine.n, fine.n, -1),
                         dual.reshape(fine.n, fine.n, -1))
    costs = dict(
        pitch=fine.inverse_pitch, n_fine=fine.n, lu_nnz=lu.nnz, rhs_forward=len(theta),
        rhs_transpose=len(xy), factor_wall_s=factor_wall, factor_cpu_s=factor_cpu,
        contraction_wall_s=perf_counter() - before_contraction,
        contraction_cpu_s=process_time() - contraction_cpu,
        forward_residual=rel(matrix @ scattered - rhs, rhs),
        transpose_residual=rel(matrix.T @ dual[fine.active] - dual_rhs, dual_rhs),
        wall_s=perf_counter() - start, cpu_s=process_time() - cpu_start,
    )
    return y, jac, costs


def verify():
    """Independently call the regular fine forward and compare a real tangent."""
    rng = np.random.default_rng(207034)
    theta = np.array([.17, .98, 2.63])
    angles = np.array([.07, .65, 1.3, 2.15])
    xy = 2.3 * np.column_stack((np.cos(angles), np.sin(angles)))
    polarization = np.column_stack((-np.sin(angles), np.cos(angles)))
    material = rng.uniform(.15, 3., (7, 7))
    direction = rng.normal(size=material.shape)
    fine = Fine(13)
    audit = []
    for pol in ("TM", "TE"):
        def original(m):
            _, scattered, _ = fine.solve_case(pol, theta, cell_m=m)
            return fine.ports(pol, scattered, xy, polarization)

        ports, tangent, costs = forward_tangent(fine, pol, theta, xy, polarization, material)
        expected = original(material)
        port_error = rel(ports - expected, expected)
        directional = tangent @ direction.ravel()
        differences = {}
        for step in (1e-3, 1e-4, 1e-5):
            fd = (original(material + step * direction) - original(material - step * direction)) / (2 * step)
            differences[str(step)] = rel(directional - fd, fd)
        assert port_error < 2e-11 and differences["1e-05"] < 2e-7, (pol, port_error, differences)
        assert differences["0.0001"] < differences["0.001"] / 20, (pol, differences)
        audit.append(dict(pol=pol, receiver_forward_relative=port_error, finite_difference=differences,
                          **costs))
    return audit


def case(item):
    out, shape, pol, n, pitch = item
    ident = obs_id(shape, pol)
    stem = out / "review" / "fine_tangent_cases" / f"{ident}_n{n}_p{pitch}"
    receipt = stem.with_suffix(".json")
    vectors = stem.with_suffix(".npz")
    material_mean = moments(shape, n)["mean"]
    pulse = Material(n, "pulse")
    coefficients, _ = pulse.project(material_mean)
    material = pulse.decode(coefficients)
    with np.load(out / "offline" / f"{ident}.npz") as frozen:
        tx, rx = frozen["tx_train"], frozen["rx_train"]
        theta, xy, polarization = frozen["theta"][tx], frozen["rx_xy"][rx], frozen["rx_pol"][rx]
        clean = frozen["clean"][np.ix_(rx, tx)]
    sigma = NOISE * np.linalg.norm(clean) / np.sqrt(2 * clean.size)
    y, jac, costs = forward_tangent(Fine(pitch), pol, theta, xy, polarization, material)
    arrays = dict(material=material, y=y, sigma=sigma, tx_train=tx, rx_train=rx)
    rows = []
    for kind in KINDS:
        if kind == "haar":
            support = fixed_haar(n)
        elif kind == "haar_oracle":
            support = select_haar(n, material_mean)
        else:
            support = None
        if support is not None:
            arrays[f"{kind}_support"] = support
        singular, metrics = spectrum(jac, Material(n, kind, support), sigma)
        arrays[f"{kind}_singular"] = singular
        rows.append(dict(id=ident, shape=shape, pol=pol, n=n, basis=kind,
                         material_expansion_point="pulse_truth_projection", sigma=float(sigma),
                         pitch=pitch, **metrics))
    preflight = out / "preflight" / f"{ident}.npz"
    replay = {}
    if preflight.is_file() and pitch == CHECK:
        with np.load(preflight) as reference:
            ref_m = reference[f"n{n}_pulse_material"]
            ref_y = reference[f"n{n}_pulse_y_check"][np.ix_(rx, tx)]
        replay = dict(preflight_material_max=float(np.max(np.abs(ref_m - material))),
                      preflight_y_relative=rel(y - ref_y, ref_y))
        assert replay["preflight_material_max"] == 0 and replay["preflight_y_relative"] < 2e-10, replay
    result = dict(id=ident, shape=shape, pol=pol, n=n, costs=costs, replay=replay, rows=rows)
    save(vectors, **arrays)
    dump(receipt, result)
    print(f"Fine material tangent {shape} {pol} n{n} in {costs['wall_s']:.1f}s", flush=True)
    return result


def collect_vectors(review, jobs, pitch):
    spectra = {}
    for case_id, n in jobs:
        with np.load(review / "fine_tangent_cases" / f"{case_id}_n{n}_p{pitch}.npz") as values:
            for kind in KINDS:
                spectra[f"{case_id}_n{n}_{kind}"] = values[f"{kind}_singular"]
    save(review / "fine_tangent_spectra.npz", **spectra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pitch", type=int, default=CHECK)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    start = perf_counter()
    audit = verify()
    review = out / "review"
    dump(review / "fine_tangent_audit.json", audit)
    if args.audit_only:
        return
    jobs = [(out, shape, pol, n, args.pitch) for shape in SHAPES for pol in ("TM", "TE") for n in GRIDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(case, jobs))
    collect_vectors(review, [(item["id"], item["n"]) for item in done], args.pitch)
    write_table(review / "fine_tangent_spectra.csv", [row for item in done for row in item["rows"]])
    dump(review / "fine_tangent_spectra.json", dict(
        reference="Fine FVM exact discrete derivative, common truth-projected pulse material",
        qualification=audit, wall_s=perf_counter() - start, runs=done,
    ))


if __name__ == "__main__":
    main()
