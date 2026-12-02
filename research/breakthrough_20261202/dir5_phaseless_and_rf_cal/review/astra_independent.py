"""Independent float64 replay of sealed Dir5 measurement operators and counterexamples."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import eig, solve, svdvals
from scipy.special import hankel1

HERE = Path(__file__).resolve().parents[1]
EYE_R = 50.0


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def rel(test, reference):
    return float(np.linalg.norm(test - reference) / max(np.linalg.norm(reference), 1e-30))


def relative_norm(delta, support):
    return float(np.linalg.norm(delta) / max(np.linalg.norm(support), 1e-30))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def impedance_from_currents(inwave, outwave):
    voltage = np.sqrt(EYE_R) * (inwave + outwave)
    amp = (inwave - outwave) / np.sqrt(EYE_R)
    return solve(amp.T, voltage.T, check_finite=False).T


def parallel(z, g):
    eye = np.eye(len(z))
    return solve(solve(z, eye) + g * eye, eye)


def spectral_inverse(h, g):
    # Independent of the production Schur square root. Condition of this
    # finite specimen's eigenbasis is recorded with each result.
    mu, vectors = eig(h)
    roots = np.sqrt(mu * mu + 4 * mu / g)
    candidates = np.column_stack(((mu + roots) / 2, (mu - roots) / 2))
    selected = np.argmax(candidates.real, axis=1)
    good = candidates[np.arange(len(mu)), selected]
    other = candidates[np.arange(len(mu)), 1 - selected]
    recovered = solve(vectors.T, (vectors * good).T).T
    return recovered, float(np.linalg.cond(vectors)), float(other.real.max())


def conductance_exact_norm(t):
    n = len(t)
    basis = []
    for i in range(n):
        for j in range(i, n):
            e = np.zeros((n, n), complex)
            if i == j:
                e[i, j] = 1
            else:
                e[i, j] = e[j, i] = 1 / np.sqrt(2)
            basis.append(e)
    q = np.array(basis)
    im = q - (t @ q @ t)
    # Reciprocal symmetric perturbations in an orthonormal Frobenius basis.
    linear = q.reshape(len(q), -1).conj() @ im.reshape(len(q), -1).T
    return float(1 / svdvals(linear)[-1])


def full_vie_kcl(root, case, offline, public, geom):
    """One simultaneous current/node system including all occupied cells."""
    object_id = "_".join(case.split("_")[2:4]).split("__")[0]
    raw = arrays(root / "truth" / f"{object_id}.npz")
    cells = raw["fine_active_indices"]
    side = int(geom["fine_side"])
    y, x = np.unravel_index(cells, (side, side))
    gg = geom["fine_Gii_pair_kernel"][abs(y[:, None] - y), abs(x[:, None] - x)]
    load_x = raw["chi_fine"].ravel()[cells] * (float(geom["wavenumber"]) * float(geom["fine_cellwidth"])) ** 2
    build = np.eye(len(cells)) - load_x[:, None] * gg
    idx = np.searchsorted(geom["port_ids"], public["port_ids"])
    drive = geom["fine_Gio"][np.ix_(cells, idx)]
    probe = geom["fine_Gih"][cells]
    z_air = public["known_antenna_air"]
    d = offline["series"]
    n = len(z_air)
    i = np.eye(n)
    uin = i / np.sqrt(n)
    zero_port = np.zeros((n, n))
    ztop = np.zeros((len(cells), n))
    zleft = ztop.T
    rhs = np.vstack((np.zeros((len(cells) + 2 * n, n)), 2 * np.sqrt(EYE_R) * uin))
    rows = []
    for state, g in enumerate(public["conductances"]):
        aug = np.block([[build, -load_x[:, None] * drive, ztop, ztop],
                        [1j * 48 * drive.T, -z_air, i, zero_port],
                        [zleft, -i, -g*i, i],
                        [zleft, zero_port, i, d + EYE_R*i]])
        solution = solve(aug, rhs, check_finite=False)
        j = solution[:len(cells)]
        ia, node, im = np.split(solution[len(cells):], 3)
        bout = uin - np.sqrt(EYE_R) * im
        tol_equation = relative_norm(aug @ solution - rhs, rhs)
        radiated = (offline["probe_air"] @ ia - 1j * 48 * probe.T @ j)
        rows.append(dict(case=case, g_S=float(g), active_cells=len(cells),
                         wave_rel=rel(bout, offline["raw_clean"][state]), kcl_rel=tol_equation,
                         v_node_rel=rel(node, offline["antenna"] @ ia),
                         open_original_probe_rel=rel(radiated, offline["probe_clean"]) if state == 0 else None))
    return rows


def outside_loaded_wave(total, gamma, drive):
    i = np.eye(len(total))
    amp = solve(total + EYE_R*i - gamma @ (total-EYE_R*i), 2*np.sqrt(EYE_R) * drive)
    return (total-EYE_R*i) @ amp / (2*np.sqrt(EYE_R))


def external_twins(z, d):
    n = len(z)
    i = np.eye(n)
    correction = np.diag(np.linspace(1, 2, n) * (0.2 + 2.5j))
    za, da = z + correction, d - correction
    a = i / np.sqrt(n)
    loads = [0*i, i, -i, np.diag(.72*np.exp(1j*np.arange(n))), .55*i[::-1]]
    ex = [rel(outside_loaded_wave(z+d, gm, a), outside_loaded_wave(za+da, gm, a)) for gm in loads]
    int1 = outside_loaded_wave(d+parallel(z, 1/50), 0*i, a)
    int2 = outside_loaded_wave(da+parallel(za, 1/50), 0*i, a)
    # A common internal shunt cannot separate an additional unknown shunt
    # from a passive antenna admittance at the same physical node.
    y = solve(z, i)
    moving = .0004*i
    shunt = .001*i
    def extra(y_ant, yp, g):
        return outside_loaded_wave(d + solve(y_ant+yp+g*i, i), 0*i, a)
    any_drift = [rel(extra(y, shunt, g), extra(y+moving, shunt-moving, g)) for g in (0, 1/50, 1/15)]
    return dict(external_twin_max_rel=max(ex), internal_twin_wave_rel=rel(int2, int1),
                twin_drift_min_R=float(da.diagonal().real.min()),
                twin_antenna_min_R=float(np.linalg.eigvalsh((za+za.conj().T)/2)[0]),
                unknown_internal_shunt_twin_max_rel=max(any_drift))


def rf_audit(root, out):
    geom = arrays(root / "audit/fine_geometry.npz")
    rng = np.random.default_rng(202612021715)
    selects = {"dir5_rf_s2d_005__r08", "dir5_rf_s2d_010__r16", "dir5_rf_s2d_016__r24"}
    rows, exact, blocks, witnesses, noise_rows = [], [], [], [], []
    for path in sorted((HERE / "rf_inputs/offline").glob("*.npz")):
        case = path.stem
        raw = arrays(path)
        z, d = raw["antenna"], raw["series"]
        count = len(z)
        eye = np.eye(count)
        public = arrays(HERE / "rf_inputs/public" / f"{case}__n00.npz")
        a = [impedance_from_currents(eye/np.sqrt(count), b) for b in raw["raw_clean"]]
        if case in selects:
            blocks.extend(full_vie_kcl(root, case, raw, public, geom))
        witnesses.append(dict(case=case, **external_twins(z, d)))
        noise_sets = [arrays(HERE/"rf_inputs/public"/f"{case}__n{noise:02d}.npz") for noise in (0, 1, 3)]
        for st, gs in enumerate(public["conductances"][1:], 1):
            g = float(gs)
            h = a[0] - a[st]
            zz, eigcond, other = spectral_inverse(h, g)
            eps_dir = rng.standard_normal(z.shape) + 1j*rng.standard_normal(z.shape)
            eps_dir = eps_dir + eps_dir.T
            eps_dir *= np.linalg.norm(z) / np.linalg.norm(eps_dir)
            t = solve(eye + g*z, eye)
            tn = float(np.linalg.norm(t, 2))
            limit = 1 / (1-tn*tn)
            dz = 2e-6 * eps_dir
            zp, zm = z + dz, z - dz
            hp, hm = zp-parallel(zp,g), zm-parallel(zm,g)
            dH = (hp-hm)/2
            differential = dz-t@dz@t
            zp_t, zm_t = solve(eye+g*zp, eye), solve(eye+g*zm, eye)
            finite_limit = 1/(1-np.linalg.norm(zp_t,2)*np.linalg.norm(zm_t,2))
            perf = relative_norm(dz, dH)
            rows.append(dict(case=case, g_S=g, closed_z_rel=rel(zz,z), drift_rel=rel(a[0]-zz,d),
                             difference_rel=rel(h,z-parallel(z,g)), lambda_eigenbasis_cond=eigcond,
                             other_root_largest_Re=other, norm_T=tn, upper_dZ_per_dH=limit,
                             finite_direction_gain=perf, finite_theorem_upper=float(finite_limit),
                             direction_ratio_to_bound=float(perf/finite_limit),
                             central_differential_rel=rel(dH,differential)))
            if case in selects:
                exact.append(dict(case=case, g_S=g, exact_symmetric_inverse_norm=conductance_exact_norm(t),
                                  conservative_inverse_bound=limit))
            acquisition = 'two_50_power_waves' if st == 1 else 'two_15_power_waves'
            for noise, nr in zip((0, 1, 3), noise_sets, strict=True):
                b = nr[acquisition]
                a_noise = [impedance_from_currents(eye/np.sqrt(2*count), state) for state in b]
                hn = a_noise[0] - a_noise[1]
                hn = .5 * (hn + hn.T)
                zn, _, _ = spectral_inverse(hn, g)
                noise_rows.append(dict(case=case, noise_percent=noise, g_S=g,
                                       recovered_antenna_rel=rel(zn,z),
                                       error_over_material_delta=relative_norm(zn-z,z-raw["z_air"]),
                                       recovered_drift_rel=rel(a_noise[0]-zn,d)))
    write_csv(out / "astra_rf_network.csv", rows)
    write_csv(out / "astra_rf_noise.csv", noise_rows)
    write_csv(out / "astra_rf_witness.csv", witnesses)
    return dict(cases=len(witnesses), clean_state_pairs=len(rows), noisy_state_pairs=len(noise_rows),
                max_z_rel=max(x["closed_z_rel"] for x in rows), max_d_rel=max(x["drift_rel"] for x in rows),
                max_central_difference_rel=max(x["central_differential_rel"] for x in rows),
                max_ratio_gain_to_finite_bound=max(x["direction_ratio_to_bound"] for x in rows),
                max_bad_root_real_ohm=max(x["other_root_largest_Re"] for x in rows),
                largest_eigenbasis_condition=max(x["lambda_eigenbasis_cond"] for x in rows),
                noise_branch="positive-real scalar eigenvalue selection; no production Schur root called",
                max_all_external_twins=max(x["external_twin_max_rel"] for x in witnesses),
                inner_twins_wave_rel_range=[min(x["internal_twin_wave_rel"] for x in witnesses),
                                            max(x["internal_twin_wave_rel"] for x in witnesses)],
                unknown_inner_shunt_twins_max=max(x["unknown_internal_shunt_twin_max_rel"] for x in witnesses),
                exact_sensitivity=exact, simultaneous_original_full_vie_kcl=blocks)


def three_circle(power, reference):
    """Solve power equations relative to their centroid, via a 2x2 normal matrix."""
    centers = np.array(reference, complex)
    primes = centers - centers.mean(axis=0)
    rhs = power - abs(centers)**2
    rhs = rhs - rhs.mean(axis=0)
    dx, dy = 2*primes.real, 2*primes.imag
    xx, yy, xy = (dx*dx).sum(axis=0), (dy*dy).sum(axis=0), (dx*dy).sum(axis=0)
    rx, ry = (dx*rhs).sum(axis=0), (dy*rhs).sum(axis=0)
    det = xx*yy-xy**2
    return ((yy*rx-xy*ry)+1j*(xx*ry-xy*rx))/det


def circle_pair(power, ref_a, ref_b, positive_point):
    """Geometry in the plane. Select the circle intersection nearer the known anchor."""
    center1, center2 = -ref_a, -ref_b
    size = abs(center2-center1)
    axis = (center2-center1)/size
    parallel_x = (power[0]-power[1]+size**2)/(2*size)
    height2 = power[0]-parallel_x**2
    base = center1+axis*parallel_x
    plus, minus = base+1j*axis*np.sqrt(np.maximum(height2,0)), base-1j*axis*np.sqrt(np.maximum(height2,0))
    chooser = np.abs(plus-positive_point) <= np.abs(minus-positive_point)
    return np.where(chooser, plus, minus), np.where(chooser, minus, plus), int(np.count_nonzero(height2 < 0))


def phase_cases(out):
    items = sorted((HERE/"offline_synth").glob("*.npz"))
    rows = []
    for p in items:
        truth = arrays(p)
        selection = np.ix_(truth["rx_train"],truth["tx_train"])
        clean = truth["scatter_clean"][selection].T
        for mode in ("total","scattered"):
            source = arrays(HERE/"public_synth"/("reference_"+mode)/p.name)
            bound = arrays(HERE/"public_synth"/("reference2_"+mode)/p.name)
            offset = source["f0_offset"]
            z = clean+offset
            ref = np.concatenate((np.zeros_like(z)[None],source["f0_ref_field"]))
            pow3 = np.concatenate((source["f0_ref_base_power"][None],source["f0_ref_power"]))
            raw3 = three_circle(pow3,ref)
            clean3 = three_circle(abs(z+ref)**2,ref)
            a,c,axis = [bound[k] for k in ("f0_ref_two_a","f0_ref_two_c","f0_ref_two_axis")]
            refs = np.stack((axis*(a+1j*c), axis*(-a+1j*c)))
            no2, alt, clips = circle_pair(bound["f0_ref_two_power"], refs[0], refs[1], 0)
            c2, cm, _ = circle_pair(abs(z+refs)**2, refs[0], refs[1],0)
            signed = c + (z/axis).imag
            two_power_mirror_rel = rel(abs(cm+refs)**2,abs(z+refs)**2)
            rows.append(dict(case=p.stem, mode=mode, group=str(truth["group"]),
                             three_clean=rel(clean3,z), two_clean=rel(c2,z),
                             additive_clean_power_closure_rel=rel(abs(clean3)**2,abs(z)**2),
                             additive_three_noisy_power_closure_rel=rel(abs(raw3)**2,pow3[0]),
                             mirror_same_power_rel=two_power_mirror_rel,
                             minimum_signed_margin=float(signed.min()), envelope_radius_max=float(abs(z).max()),
                             inside_disk_count=int((abs(z)<c).sum()), ports=z.size,
                             mirror_field_distance_rel=rel(cm,z), two_noisy_over_scattered=rel(no2-offset,clean),
                             three_noisy_over_scattered=rel(raw3-offset,clean),
                             negative_noisy_height_squared=clips))
    write_csv(out/"astra_power_fields.csv",rows)
    # Independent analytic ambiguity cases, including singular geometry and branch folds.
    witness = 1.1+0.3j
    vals = np.array([0,0.4,1.6], complex)
    col_err = np.max(abs(abs(witness+vals)**2 - abs(witness.conjugate()+vals)**2))
    false_r = np.array([1+2j, -1+2j])
    zmirror = witness.real+1j*(-4-witness.imag)
    wrong, _, _ = circle_pair(abs(zmirror+false_r)**2, false_r[0],false_r[1],0)
    selected = dict(collinear_three_abs=float(col_err), distinct_mirror_separation=float(2*abs(witness.imag)),
                    two_state_outside_upper_branch_abs_error=float(abs(wrong-zmirror)),
                    two_state_outside_same_powers_abs=float(np.max(abs(abs(zmirror+false_r)**2-abs(witness+false_r)**2))))
    rr = np.array([0, 1, 1j])
    mis = np.exp(-.51j)*rr
    xp = three_circle(abs(witness+mis)**2,rr)
    selected.update(common_reference_rotation_phase_bias_rad=float(np.angle(xp/witness)),
                    common_reference_rotation_absolute_power_closure=float(abs(abs(xp)**2-abs(witness)**2)))
    # Check Fisher/variance coefficients against the realized linear responses
    # of the maps to three independent normalized power perturbations.
    rho = 1.37
    r3 = rho*np.exp(2j*np.pi*np.arange(3)/3)
    p3 = abs(witness+r3)**2
    diff = []
    for j in range(3):
        d = np.eye(3)[j]*1e-5
        dz = (three_circle(p3+d,r3)-three_circle(p3-d,r3))/(2e-5)
        diff.append([dz.real,dz.imag])
    c3 = np.asarray(diff).T@np.asarray(diff)
    c3_theory = np.eye(2)/(6*rho**2)
    p2 = abs(witness+false_r)**2
    diff2 = []
    for j in range(2):
        d = np.eye(2)[j]*1e-5
        hi = circle_pair(p2+d, false_r[0],false_r[1],0)[0]
        lo = circle_pair(p2-d, false_r[0],false_r[1],0)[0]
        dz = (hi-lo)/(2e-5)
        diff2.append([dz.real,dz.imag])
    c2 = np.asarray(diff2).T@np.asarray(diff2)
    x,y = witness.real,witness.imag
    c2_theory = np.array([[1, -x/(2+y)],[-x/(2+y), (1+x*x)/(2+y)**2]])/8
    return dict(views=len(rows), max_3_clean_rel=max(x["three_clean"] for x in rows),
                max_2_clean_rel=max(x["two_clean"] for x in rows),
                max_power_mirror_rel=max(x["mirror_same_power_rel"] for x in rows),
                min_signed_margin=min(x["minimum_signed_margin"] for x in rows),
                outside_declared_disk_samples=sum(x["ports"]-x["inside_disk_count"] for x in rows),
                samples=sum(x["ports"] for x in rows), controls=selected,
                covariance_jacobian_equilateral_three_rel=rel(c3,c3_theory),
                covariance_jacobian_bounded_two_rel=rel(c2,c2_theory))


def green_values(r,k):
    return .25j*hankel1(0,k*r)


def local_square_to_external(centers, external, h, k):
    nodes, w = np.polynomial.legendre.leggauss(8)
    result = np.zeros((len(centers),len(external)),complex)
    shift = centers[:,None] - external[None]
    for x, wx in zip(nodes,w,strict=True):
        for y,wy in zip(nodes,w,strict=True):
            dxy = shift + np.array([x,y])*h/2
            result += wx*wy/4*green_values(np.linalg.norm(dxy,axis=2),k)
    return result


def shift_and_point(root, out, fine_case, k_pair):
    """Full original 88² current/point equations; production Schur code is not imported."""
    tr = arrays(HERE/"offline_synth"/(fine_case+".npz"))
    raw = arrays(HERE/"offline_synth/forward"/(fine_case+".npz"))
    m = raw["fine_chi"]
    n = len(m)
    k, width = float(tr["k"]),float(tr["width"])
    h = width/n
    delta = np.array([.19,-.13])
    i = raw["active"]
    yy,xx = np.unravel_index(i,m.shape)
    centers = (np.column_stack((xx,yy))+.5)*h - width/2
    rx,point = raw["xy_rx"],raw["point_reference_positions"]
    s_dir = np.column_stack((np.cos(raw["theta_tx"]),np.sin(raw["theta_tx"])))
    incoming = np.exp(-1j*k*(centers@s_dir.T))*np.prod(np.sinc(k*h*s_dir/(2*np.pi)),axis=1)
    receiver = (k*h)**2 * local_square_to_external(centers,rx,h,k).T
    receive_orig = receiver@raw["fine_current"]
    moved = (k*h)**2*local_square_to_external(centers+delta,rx,h,k).T @ (raw["fine_current"]*np.exp(-1j*k*(s_dir@delta)))
    view_dirs = rx/np.linalg.norm(rx,axis=1)[:,None]
    ff = np.exp(-1j*k*(view_dirs@centers.T))@raw["fine_current"]
    ff_mov = np.exp(-1j*k*(view_dirs@(centers+delta).T))@(raw["fine_current"]*np.exp(-1j*k*(s_dir@delta)))
    yobs = arrays(HERE/"public_synth/total"/(fine_case+".npz"))
    retained = np.ix_(tr["rx_train"],tr["tx_train"])
    phi = .83
    g = (k*h)**2 * k_pair[abs(yy[:,None]-yy),abs(xx[:,None]-xx)]
    chi = m.ravel()[i]
    xg = chi[:,None]*g
    vol = np.eye(len(i))-xg
    baseline_equation = chi[:,None]*incoming
    rotated_state = np.exp(1j*phi)*raw["fine_current"]
    rotation_rel=relative_norm(vol@rotated_state-baseline_equation,baseline_equation)
    block_rows = []
    pinner = local_square_to_external(centers,point,h,k)
    direct = green_values(np.linalg.norm(rx[:,None]-point[None],axis=2),k)
    target_inc = np.exp(-1j*k*(point@s_dir.T))
    for idx in range(len(point)):
        actual,empty = [], []
        for alpha in (.55+.15j,.05+.55j):
            block = np.block([[vol, -(chi*pinner[:,idx])[:,None]],
                              [(-alpha*(k*h)**2*pinner[:,idx])[None], np.ones((1,1))]])
            rhs = np.vstack((baseline_equation,alpha*target_inc[idx]))
            current = solve(block,rhs,check_finite=False)
            combined = receiver@current[:-1]+direct[:,idx,None]*current[-1]
            actual.append(combined)
            empty.append(direct[:,idx,None]*(alpha*target_inc[idx]))
        ref = np.array([np.zeros_like(receive_orig),*empty])
        loss = np.array([abs(s)**2 for s in (receive_orig,*actual)])
        estimate = three_circle(loss,ref)
        block_rows.append(dict(fixture=("near","far")[idx],
                               additive_error_vs_scattered=rel(estimate,receive_orig),
                               actual_reference_vs_empty_reference=rel(np.asarray(actual)-receive_orig,empty),
                               existing_power_triple_closure_rel=rel(abs(estimate)**2,loss[0]),
                               additive_design_clean_closure_rel=rel(abs(three_circle(abs(receive_orig+ref)**2,ref))**2,loss[0])))
    return dict(case=fine_case, active=len(i), fixed_translation_lambda=delta.tolist(),
                original_scattered_rel=rel(receive_orig,tr["scatter_clean"]),
                fixed_near_scattered_power_change=rel(abs(moved[retained])**2,abs(receive_orig[retained])**2),
                fixed_near_total_power_change=rel(abs(moved[retained]+yobs["f0_offset"].T)**2,
                                                   abs(receive_orig[retained]+yobs["f0_offset"].T)**2),
                plane_far_scattered_power_change=rel(abs(ff_mov)**2,abs(ff)**2),
                physically_rotated_current_residual=rotation_rel, predicted_rotation_residual=float(abs(np.exp(1j*phi)-1)),
                full_vie_point_solves=block_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mimo", type=Path, required=True,
                        help="Parent mimo_invfree_cie_20261201 directory with fine_forward.py and data/")
    args = parser.parse_args()
    out = HERE/"review"
    wall,cpu = perf_counter(),process_time()
    import sys
    sys.path.insert(0,str(args.mimo))
    from fine_forward import pair_kernel
    sys.path.pop(0)
    rf = rf_audit(args.mimo/"data",out)
    amp = phase_cases(out)
    pair = pair_kernel(2*np.pi,88,4.8/88)
    selected = [shift_and_point(args.mimo,out,name,pair) for name in ("dir5_pw_02","dir5_pw_09")]
    report = dict(dtype="complex128/float64", generated_before_image_score="offline physical audit only",
                  machine="local Mac CPU, 1 numerical thread", independent_rf=rf, independent_power=amp,
                  finite_geometry=selected, original_archive=str(args.mimo.resolve()),
                  cpu_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    write_json(out/"ASTRA_DOUBLE_AUDIT.json",report)
    print(json.dumps(dict(rf=rf["max_z_rel"], power=amp["max_3_clean_rel"], full_kcl=max(row["wave_rel"] for row in rf["simultaneous_original_full_vie_kcl"]),
                              seconds=report["wall_seconds"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
