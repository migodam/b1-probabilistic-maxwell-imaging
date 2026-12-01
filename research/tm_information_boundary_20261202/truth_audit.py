"""Offline mesh discrepancy and original-frequency finite-contrast witnesses."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.sparse import coo_matrix, diags, kronsum
from scipy.sparse.linalg import splu
from scipy.special import hankel1

if __package__:
    from .generate import (APERTURES, HELD_RX, HELD_TX, NOISE, N_TRAIN, OUTPUT, TRAIN_ANGLES,
                           angle_index, case_id, condition_solves, make_operator, observation_id,
                           save_json, save_npz)
    from .physics import points
    from .specimens import LOSS, RX_RADIUS, SPECIMENS, WIDTH, render
else:
    from generate import (APERTURES, HELD_RX, HELD_TX, NOISE, N_TRAIN, OUTPUT, TRAIN_ANGLES,
                          angle_index, case_id, condition_solves, make_operator, observation_id,
                          save_json, save_npz)
    from physics import points
    from specimens import LOSS, RX_RADIUS, SPECIMENS, WIDTH, render


VARIANTS = {"tm01": ("fill_cavity", "axisym_pair"), "tm02": ("no_weak", "stronger_weak"),
            "tm03": ("no_weak", "fill_cavity"), "tm04": ("no_weak", "stronger_weak")}


def field_discrepancy(left, right):
    delta = np.linalg.norm(left - right)
    return dict(absolute=float(delta), relative=float(delta / np.linalg.norm(right)),
                complex_rms=float(delta / np.sqrt(right.size)))


def aperture_discrepancies(candidate, reference):
    values = {}
    for aperture in APERTURES:
        index = angle_index(aperture)
        select = np.ix_(index, index)
        values[aperture] = field_discrepancy(candidate[select], reference[select])
    return values


def available(output, specimen, d):
    cid = case_id(specimen, d)
    return (output / "logs" / f"{cid}.json").is_file()


def fd_axis(side, h, pad, k, strength):
    """Five-point complex-coordinate second derivative with zero exterior."""
    length = side + 2 * pad
    x = (np.arange(-2, length + 2) - pad + .5) * h - WIDTH / 2
    depth = np.maximum(abs(x) - WIDTH / 2, 0) / (pad * h)
    stretched = x + 1j * strength * np.sign(x) * depth**4 / k
    rows, columns, values = [], [], []
    for i in range(length):
        offsets = (stretched[i:i+5] - stretched[i+2]) / h
        weights = np.linalg.solve(offsets[None, :]**np.arange(5)[:, None], [0, 0, 2, 0, 0]) / h**2
        for col, weight in zip(range(i-2, i+3), weights, strict=True):
            if 0 <= col < length:
                rows.append(i)
                columns.append(col)
                values.append(weight)
    return coo_matrix((values, (rows, columns)), shape=(length, length)).tocsc()


def independent_fd_field(d, m, tx, rx, *, pml_width=.25, pml_strength=8.0):
    """Fourth-order Helmholtz grid/PML check independent of the VIE interior."""
    start_wall, start_cpu = perf_counter(), process_time()
    side = m.shape[0]
    k, h = 2 * np.pi * d, WIDTH / side
    pad = int(np.ceil(max(pml_width, np.pi / (2 * k)) / h))
    length = side + 2 * pad
    axis = fd_axis(side, h, pad, k, pml_strength)
    contrast = (1 + 1j * LOSS) * m
    padded = np.pad(contrast, pad).ravel()
    matrix = kronsum(axis, axis, format="csc") + diags(k**2 * (1 + padded), format="csc")
    lu_wall, lu_cpu = perf_counter(), process_time()
    lu = splu(matrix)
    lu_wall, lu_cpu = perf_counter() - lu_wall, process_time() - lu_cpu
    centers = points(side, WIDTH)
    active_m = np.flatnonzero(m)
    iy, ix = np.divmod(active_m, side)
    active = (iy + pad) * length + ix + pad
    tx_vectors = np.column_stack((np.cos(tx), np.sin(tx)))
    rxy = RX_RADIUS * np.column_stack((np.cos(rx), np.sin(rx)))
    distances = np.linalg.norm(rxy[:, None] - centers[None, active_m], axis=2)
    receiver = .25j * (k * h)**2 * hankel1(0, k * distances)
    pred = np.empty((len(tx), len(rx)), dtype=complex)
    max_relative = 0.0
    source_wall, source_cpu = perf_counter(), process_time()
    for start in range(0, len(tx), 8):
        stop = min(start + 8, len(tx))
        incident = np.exp(-1j * k * centers[active_m] @ tx_vectors[start:stop].T)
        q = contrast.ravel()[active_m, None]
        rhs = np.zeros((length**2, stop - start), order="F", dtype=complex)
        rhs[active] = -k**2 * q * incident
        scattered = lu.solve(rhs)
        residual = np.linalg.norm(matrix @ scattered - rhs, axis=0) / np.maximum(
            np.linalg.norm(rhs, axis=0), 1e-300)
        max_relative = max(max_relative, float(max(residual)))
        pred[start:stop] = (receiver @ (q * (incident + scattered[active]))).T
    if not np.all(np.isfinite(pred)) or max_relative > 1e-8:
        raise RuntimeError(f"Finite-difference residual {max_relative:.4g}")
    result = dict(side=side, pml_width=pad*h, pml_strength=pml_strength, padded_side=length,
                  linear_error=max_relative, solve_wall_s=perf_counter()-source_wall,
                  solve_cpu_s=process_time()-source_cpu, lu_wall_s=lu_wall, lu_cpu_s=lu_cpu,
                  wall_s=perf_counter()-start_wall, cpu_s=process_time()-start_cpu,
                  counts=dict(linear_rhs=len(tx), lu=1))
    return pred, result


def grid_audit(specimen, d, output=OUTPUT, *, side=None, mesh="coarse", quadrature=None,
               subpixels=13, overwrite=False):
    """Compare fresh independent raster on a specified grid against sealed clean fields."""
    cid = case_id(specimen, d)
    if not available(output, specimen, d):
        raise FileNotFoundError(f"No sealed acquisition for {cid}")
    with np.load(output / "online" / f"{observation_id(specimen, d, 360, .01)}.npz") as pub:
        inverse_side = int(pub["inverse_side"])
        inverse_quad = str(pub["inverse_quadrature"])
    with np.load(output / "truth" / f"{cid}.npz") as parent:
        primary_side = int(parent["side"])
        primary_quad = str(parent["quadrature"])
    with np.load(output / "heldout" / f"{cid}.npz") as ref:
        full_ref = ref["Y"]
    if mesh == "coarse":
        side = inverse_side if side is None else side
        quadrature = inverse_quad if quadrature is None else quadrature
    elif mesh == "refine":
        side = 192 if side is None else side
        quadrature = primary_quad if quadrature is None else quadrature
    else:
        side = 192 if side is None else side
        quadrature = "fourth_order_fdfd"
    audit_dir = output / "audit" / "grid"
    stem = f"{cid}__{mesh}{side}__{quadrature}"
    metadata = audit_dir / f"{stem}.json"
    if metadata.is_file() and not overwrite:
        return

    tx, rx = np.r_[TRAIN_ANGLES, HELD_TX], np.r_[TRAIN_ANGLES, HELD_RX]
    raster = render(specimen, side, subpixels)
    if mesh == "cross":
        field, solve = independent_fd_field(d, raster.m, tx, rx)
    else:
        op = make_operator(d, side, tx, rx, quadrature=quadrature, dense_limit=14500)
        state = op.state(raster.m, need_rx=False)
        field, solve = state.data, condition_solves(op, state)
    fit_delta = aperture_discrepancies(field[:N_TRAIN, :N_TRAIN], full_ref[:N_TRAIN, :N_TRAIN])
    ntrain = N_TRAIN
    heldout_discrepancies = {}
    for aperture in APERTURES:
        i = angle_index(aperture)
        selection = np.ix_(i, i)
        phys_diff = field[selection] - full_ref[selection]
        discr_norm = np.linalg.norm(phys_diff)
        fit_delta[aperture]["by_noise"] = by_noise = {}
        for rho in NOISE:
            with np.load(output / "online" / f"{observation_id(specimen, d, aperture, rho)}.npz") as online:
                radius = float(online["radius"])
                noise = online["Y"] - full_ref[selection]
            by_noise[str(rho)] = dict(
                radius=radius,
                noisy_target_residual=float(np.linalg.norm(phys_diff - noise)),
                residual_triangle_radius=float(radius + discr_norm),
                residual_rss_scale=float(np.hypot(radius, discr_norm)),
                noise_discrepancy_cosine=float(np.vdot(noise, phys_diff).real / max(radius * discr_norm, 1e-300)))
        t = ntrain + angle_index(aperture, HELD_TX)
        r = ntrain + angle_index(aperture, HELD_RX)
        parts = {"tx": np.ix_(t, i), "rx": np.ix_(i, r), "both": np.ix_(t, r)}
        heldout_discrepancies[aperture] = {
            part: field_discrepancy(field[view], full_ref[view]) for part, view in parts.items()}
    record = dict(case_id=cid, diameter_wavelengths=d, mesh=mesh, side=side, subpixels=subpixels,
                  quadrature=quadrature, primary_side=primary_side, primary_quadrature=primary_quad,
                  fit=fit_delta, heldout=heldout_discrepancies, solve=solve)
    save_npz(audit_dir / f"{stem}.npz", Y=field, m=raster.m, strong=raster.strong,
             weak=raster.weak, cavity=raster.cavity, background=raster.background)
    save_json(metadata, record)
    print(f"{stem}: max aperture discrepancy {max(item['relative'] for item in fit_delta.values()):.4%}", flush=True)


def verify_case(specimen, d, output=OUTPUT, *, overwrite=False):
    """Verify the paired angular/noise contract against independently stored truth."""
    cid = case_id(specimen, d)
    receipt = output / "audit" / "verification" / f"{cid}.json"
    if receipt.is_file() and not overwrite:
        return
    with np.load(output / "truth" / f"{cid}.npz") as recorded:
        clean = recorded["Y_clean"]
        side = int(recorded["side"])
        m = recorded["m"]
        if not (np.all(np.isfinite(m)) and 0 <= m.min() <= m.max() <= 3):
            raise ValueError(f"{cid}: invalid material amplitudes")
        for part in ("strong", "weak", "cavity", "background"):
            band = recorded[part]
            if band.shape != m.shape or not np.all((band >= 0) & (band <= 1)):
                raise ValueError(f"{cid}: invalid {part} material mask")
        for role in ("tx_total", "rx_total"):
            if recorded[role].shape != (side**2, N_TRAIN):
                raise ValueError(f"{cid}: malformed reciprocal field factor")
    with np.load(output / "heldout" / f"{cid}.npz") as held:
        for role, expected in (("tx", HELD_TX), ("rx", HELD_RX)):
            actual = held[f"{role}_held_angles"]
            if not np.array_equal(actual, expected) or np.any(np.isin(actual, TRAIN_ANGLES)):
                raise ValueError(f"{cid}: overlapping or invalid {role} holdout")
        if not np.array_equal(held["Y"][:N_TRAIN, :N_TRAIN], clean):
            raise ValueError(f"{cid}: holdout master matrix differs from offline clean data")

    with np.load(output / "online" / f"{observation_id(specimen, d, 360, .25)}.npz") as master:
        direction = (master["Y"] - clean) / float(master["radius"])
    maximum_radius_error = 0.0
    maximum_direction_error = 0.0
    for aperture in APERTURES:
        idx = angle_index(aperture)
        selection = np.ix_(idx, idx)
        reference = clean[selection]
        unit = direction[selection] / np.linalg.norm(direction[selection])
        for rho in NOISE:
            path = output / "online" / f"{observation_id(specimen, d, aperture, rho)}.npz"
            with np.load(path) as observed:
                radius = float(observed["radius"])
                if not (np.array_equal(observed["tx_angles"], TRAIN_ANGLES[idx]) and
                        np.array_equal(observed["rx_angles"], TRAIN_ANGLES[idx])):
                    raise ValueError(f"{path.name}: angle mismatch")
                if not np.isclose(float(observed["sigma"]), radius / np.sqrt(reference.size), rtol=1e-12, atol=0):
                    raise ValueError(f"{path.name}: complex noise RMS mismatch")
                scaled = (observed["Y"] - reference) / radius
                maximum_radius_error = max(maximum_radius_error, abs(radius / np.linalg.norm(reference) - rho),
                                           abs(np.linalg.norm(scaled) - 1))
                maximum_direction_error = max(maximum_direction_error, np.linalg.norm(scaled - unit))
    if max(maximum_radius_error, maximum_direction_error) > 1e-12:
        raise ValueError(f"{cid}: fixed-radius or paired direction audit failed")
    save_json(receipt, dict(case_id=cid, maximum_radius_error=maximum_radius_error,
                            maximum_direction_error=maximum_direction_error, observations=9))
    print(f"{cid}: nine cases verified, direction error {maximum_direction_error:.3g}", flush=True)


def continuum_shell(d, output=OUTPUT):
    """Evaluate independent continuous circular TM fields at every recorded port."""
    if __package__:
        from .astra_modal_check import cylinder_field
    else:
        from astra_modal_check import cylinder_field

    cid = case_id("tm01", d)
    with np.load(output / "heldout" / f"{cid}.npz") as sealed:
        recorded = sealed["Y"]
        tx, rx = sealed["tx_angles"], sealed["rx_angles"]
    continuum = cylinder_field(2*np.pi*d, .5, 2*(1+1j*LOSS), RX_RADIUS, rx, tx,
                               inner_radius=.34, incident_sign=-1).T
    full = np.s_[:N_TRAIN, :N_TRAIN]
    relative = aperture_discrepancies(recorded[full], continuum[full])
    directory = output / "audit" / "grid"
    values = dict(case_id=cid, fit=relative, method="continuous layered-cylinder modal series")
    for path in sorted(directory.glob(f"{cid}__cross*__fourth_order_fdfd.npz")):
        with np.load(path) as record:
            values[path.stem] = aperture_discrepancies(record["Y"][full], continuum[full])
    save_npz(directory / f"{cid}__continuous.npz", Y=continuum, tx_angles=tx, rx_angles=rx)
    save_json(directory / f"{cid}__continuous.json", values)
    formatted = [f"{relative[a]['relative']:.3%}" for a in APERTURES]
    print(f"{cid}: continuous full/half/narrow discrepancies {formatted}", flush=True)


def derivative_check(specimen, d, output=OUTPUT, *, side=48):
    """Audit the reciprocity derivative against finite difference, transpose and direct FFT checks."""
    start_wall, start_cpu = perf_counter(), process_time()
    op = make_operator(d, side, TRAIN_ANGLES[2::8], TRAIN_ANGLES[3::8])
    m = render(specimen, side, 9).m.ravel()
    rng = np.random.default_rng(800)
    support = (m > .2) & (m < 2.7)
    delta = np.zeros_like(m)
    delta[support] = rng.standard_normal(np.sum(support))
    delta /= max(abs(delta))
    cotangent = rng.standard_normal(op.data_shape) + 1j*rng.standard_normal(op.data_shape)
    s = op.state(m)
    action = op.jvp(s, delta)
    finite_difference = {}
    for eta in (2e-3, 2e-4, 2e-5):
        fd = (op.forward(m + eta*delta) - op.forward(m - eta*delta)) / (2*eta)
        finite_difference[eta] = float(np.linalg.norm(action - fd) / np.linalg.norm(action))
    left = np.vdot(cotangent, action).real
    adjoint_error = abs(left - op.jtp(s, cotangent) @ delta) / max(abs(left), 1)
    fft_propagation = op.green(s.current)
    predicted = op.jacobian(s) @ delta
    op.dense_green()
    dense_propagation = op.green(s.current)
    rec = dict(case_id=case_id(specimen, d), side=side, linear_error=s.linear_error,
               finite_difference=finite_difference, adjoint_absolute_over_max=float(adjoint_error),
               jacobian_action_relative_error=float(np.linalg.norm(predicted - action.ravel()) / np.linalg.norm(action)),
               green_fft_dense_relative_error=float(np.linalg.norm(fft_propagation - dense_propagation) /
                                                   np.linalg.norm(fft_propagation)),
               wall_s=perf_counter() - start_wall, cpu_s=process_time() - start_cpu, counts=dict(op.counts))
    save_json(output / "audit" / "verification" / f"{rec['case_id']}__derivative{side}.json", rec)
    print(f"{rec['case_id']}: relative derivative error {finite_difference[2e-5]:.3g}", flush=True)


def compare_material(specimen, d, alternate_m, output=OUTPUT, *, basis=None):
    """Compute true fields and finite-pair noise-ball tests for a supplied real fine material."""
    cid = case_id(specimen, d)
    with np.load(output / "truth" / f"{cid}.npz") as unpack:
        keys = ("m", "strong", "weak", "cavity", "background", "side", "quadrature", "Y_clean",
                "coeff", "loss", "tx_total", "rx_total")
        truth = {key: unpack[key] for key in keys}
    delta = np.asarray(alternate_m).reshape(-1) - truth["m"].ravel()
    lin = truth["coeff"] * (1 + 1j * truth["loss"]) * (
        truth["tx_total"].T @ (delta[:, None] * truth["rx_total"]))
    op = make_operator(d, int(truth["side"]), quadrature=str(truth["quadrature"]), dense_limit=14500)
    state = op.state(alternate_m, need_rx=False)
    actual = state.data - truth["Y_clean"]
    material = {"l2_relative": float(np.linalg.norm(delta) / np.linalg.norm(truth["m"])),
                "rms": float(np.sqrt(np.mean(delta**2))), "max_amplitude": float(max(abs(delta))),
                "weighted_region_rms": {}}
    if basis is not None:
        material["basis"] = basis
    for name in ("strong", "weak", "cavity", "background"):
        weight = truth[name].ravel()
        if np.sum(weight):
            material["weighted_region_rms"][name] = float(np.sqrt(weight @ (delta**2) / np.sum(weight)))
    result = dict(case_id=cid, side=int(truth["side"]), material=material,
                  solve=condition_solves(op, state), aperture={})
    for ap in APERTURES:
        index = angle_index(ap)
        s = np.ix_(index, index)
        cd, ad = truth["Y_clean"][s], state.data[s]
        gap = np.linalg.norm(ad - cd)
        c_norm, a_norm = np.linalg.norm(cd), np.linalg.norm(ad)
        result["aperture"][ap] = record = dict(
            clean_center_gap=float(gap), clean_center_gap_relative_base=float(gap / c_norm),
            tangent_gap_relative_base=float(np.linalg.norm(lin[s]) / c_norm),
            relative_taylor_error=float(np.linalg.norm(lin[s] - actual[s]) / max(gap, 1e-300)),
            minimum_common_relative_radius=float(gap / (c_norm + a_norm)),
            noise={})
        for rho in NOISE:
            path = output / "online" / f"{observation_id(specimen, d, ap, rho)}.npz"
            with np.load(path) as z:
                observed = z["Y"]
                fixed_radius = float(z["radius"])
            alt_residual = float(np.linalg.norm(ad - observed))
            record["noise"][str(rho)] = dict(
                fixed_radius=fixed_radius,
                independent_relative_balls_intersect=bool(gap <= rho * (c_norm + a_norm)),
                fixed_radius_balls_intersect=bool(gap <= 2 * fixed_radius),
                alternate_fits_actual_fixed_radius=bool(alt_residual <= fixed_radius),
                alternate_fits_actual_own_radius=bool(alt_residual <= rho * a_norm),
                alternate_actual_residual=alt_residual,
                alternate_actual_residual_over_fixed_radius=alt_residual / fixed_radius)
    return result, state.data, lin


def witness(specimen, d, output=OUTPUT, *, variant=None, overwrite=False):
    cid = case_id(specimen, d)
    with np.load(output / "truth" / f"{cid}.npz") as z:
        side, subpixels = int(z["side"]), int(z["subpixels"])
    for key in VARIANTS[specimen] if variant is None else (variant,):
        path = output / "audit" / "witness" / f"{cid}__{key}"
        metadata = path.with_suffix(".json")
        if metadata.is_file() and not overwrite:
            continue
        alt = render(specimen, side, subpixels, variant=key).m
        rec, field, linear_difference = compare_material(specimen, d, alt, output, basis=key)
        save_npz(path.with_suffix(".npz"), m=alt, Y=field, linear_difference=linear_difference)
        save_json(metadata, rec)
        minimums = [rec["aperture"][ap]["minimum_common_relative_radius"] for ap in APERTURES]
        print(f"{cid} {key}: intersecting relative radii {[f'{u:.2%}' for u in minimums]}", flush=True)


def witness_crosscheck(specimen, d, variant, aperture, noise, output=OUTPUT, *, side=192):
    """Independently re-evaluate both finite hypotheses at the same archived noisy observation."""
    ident = observation_id(specimen, d, aperture, noise)
    with np.load(output / "online" / f"{ident}.npz") as recorded:
        observed, radius = recorded["Y"], float(recorded["radius"])
        tx, rx = recorded["tx_angles"], recorded["rx_angles"]
    fields = {}
    result = dict(obs_id=ident, side=side, diameter_wavelengths=d, radius=radius)
    for hypothesis in ("base", variant):
        material = render(specimen, side, 13, variant=hypothesis).m
        field, compute = independent_fd_field(d, material, tx, rx)
        fields[hypothesis] = field
        residual = float(np.linalg.norm(field - observed) / radius)
        result[hypothesis] = dict(residual_over_radius=residual, fits=residual <= 1, solve=compute)
    path = output / "audit" / "witness_cross" / f"{ident}__{variant}__side{side}"
    save_npz(path.with_suffix(".npz"), **fields)
    save_json(path.with_suffix(".json"), result)
    print(f"{ident} {variant}: independent base and alternate residual/r = "
          f"{result['base']['residual_over_radius']:.6f}, {result[variant]['residual_over_radius']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("coarse", "refine", "cross", "continuum", "derivative", "verify",
                                         "witness", "witness-cross"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--specimen", choices=SPECIMENS, action="append")
    parser.add_argument("--sizes", default="1,2.5,4,6")
    parser.add_argument("--side", type=int)
    parser.add_argument("--quadrature", choices=("square", "disk", "deconvolved"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--variant", choices=("no_weak", "stronger_weak", "fill_cavity", "axisym_pair"))
    parser.add_argument("--aperture", type=int, choices=APERTURES, default=90)
    parser.add_argument("--noise", type=float, choices=NOISE, default=.25)
    args = parser.parse_args()
    if args.mode == "witness-cross" and args.variant is None:
        parser.error("witness-cross requires --variant")
    for d in map(float, args.sizes.split(",")):
        if args.mode == "continuum":
            if available(args.output, "tm01", d):
                continuum_shell(d, args.output)
            continue
        for specimen in args.specimen or SPECIMENS:
            if args.mode == "derivative":
                derivative_check(specimen, d, args.output, side=args.side or 48)
                continue
            if not available(args.output, specimen, d):
                print(f"{case_id(specimen, d)}: awaiting sealed case", flush=True)
                continue
            if args.mode == "witness":
                witness(specimen, d, args.output, variant=args.variant, overwrite=args.overwrite)
            elif args.mode == "witness-cross":
                witness_crosscheck(specimen, d, args.variant, args.aperture, args.noise,
                                   args.output, side=args.side or 192)
            elif args.mode == "verify":
                verify_case(specimen, d, args.output, overwrite=args.overwrite)
            else:
                grid_audit(specimen, d, args.output, side=args.side, mesh=args.mode,
                           quadrature=args.quadrature, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
