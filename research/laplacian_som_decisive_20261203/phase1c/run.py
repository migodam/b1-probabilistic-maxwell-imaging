"""Replay physical forward and material tangents on the archived TM cohort."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, svd, svdvals

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1] / "tm_scattering_pathology_20261202"
sys.path.insert(0, str(PARENT))
from physics import CoarseTM, load_model


def norm(x):
    return np.linalg.norm(x.ravel())


def timing(start):
    return perf_counter() - start[0], process_time() - start[1]


def start_time():
    return perf_counter(), process_time()


def angle(a, b):
    denominator = norm(a) * norm(b)
    return np.degrees(np.arccos(np.clip(np.vdot(a, b).real / denominator, -1, 1))) if denominator else np.nan


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        columns = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


class Physical:
    def __init__(self, model):
        self.model = model
        self.port = model.port
        self.incident = model.incident
        self.green_rhs = 0
        _, s, vh = svd(self.port, full_matrices=False, check_finite=False)
        bright = vh[s > 0.10 * s[0]].conj().T
        y, x = np.divmod(np.arange(model.size), model.n)
        wave = np.arange(-2, 3)
        kx, ky = np.meshgrid(wave, wave)
        fourier = np.exp(2j * np.pi * (x[:, None] * kx.ravel() + y[:, None] * ky.ravel()) / model.n) / model.n
        self.z = np.linalg.qr(np.column_stack((bright, fourier)))[0]
        self.zh = self.z.conj().T.copy()
        self.gz = self.green(self.z)

    def green(self, values):
        self.green_rhs += values.shape[1]
        return self.model.G(values)

    def q(self, values):
        return values - self.z @ (self.zh @ values)

    def row_q(self, rows):
        return rows - (rows @ self.z) @ self.zh

    def row_xg(self, rows, x):
        return self.green((rows * x).T).T

    def exact(self, x, tangent):
        y, current, field = self.model.forward(x)
        jac = self.model.jacobian(x, field) if tangent else None
        return y, current, jac

    def projected(self, x, steps):
        b = x[:, None] * self.incident
        d, gd = self.z, self.gz
        particular = np.zeros_like(b)
        gp = np.zeros_like(b)
        for _ in range(steps):
            d = self.z + self.q(x[:, None] * gd)
            gd = self.green(d)
            particular = self.q(b + x[:, None] * gp)
            gp = self.green(particular)
        coarse = self.zh @ (d - x[:, None] * gd)
        factor = lu_factor(coarse, check_finite=False)
        coordinates = lu_solve(factor, self.zh @ (b - particular + x[:, None] * gp), check_finite=False)
        current = particular + d @ coordinates
        field = self.incident + gp + gd @ coordinates
        return self.port @ current, current, (factor, d, coordinates, field, steps)

    def projected_jac(self, x, state):
        factor, d, coordinates, field, steps = state
        reduced_response = lu_solve(factor, (self.port @ d).T, trans=1, check_finite=False).T @ self.zh
        jac = reduced_response[:, None, :] * field.T[None, :, :]
        if steps:
            partial_field = self.incident + self.gz @ coordinates
            fields = [partial_field]
            for _ in range(1, steps):
                fields.append(partial_field + self.green(self.q(x[:, None] * fields[-1])))
            row = self.port - reduced_response + self.row_xg(reduced_response, x)
            for k in reversed(range(steps)):
                projected_row = self.row_q(row)
                jac += projected_row[:, None, :] * fields[k].T[None, :, :]
                if k:
                    row = self.row_xg(projected_row, x)
        return jac

    def exact_schur(self, x, tangent):
        complement = np.linalg.qr(self.z, mode="complete")[0][:, self.z.shape[1]:]
        complement_h = complement.conj().T
        ac = self.z - x[:, None] * self.gz
        af = complement - x[:, None] * (self.model.dense_green @ complement)
        acc, acf = self.zh @ ac, self.zh @ af
        afc, aff = complement_h @ ac, complement_h @ af
        factor_ff = lu_factor(aff, overwrite_a=True, check_finite=False)
        closure = lu_solve(factor_ff, afc, check_finite=False)
        factor = lu_factor(acc - acf @ closure, check_finite=False)
        b = x[:, None] * self.incident
        effective = lu_solve(factor_ff, complement_h @ b, check_finite=False)
        coarse = lu_solve(factor, self.zh @ b - acf @ effective, check_finite=False)
        current = self.z @ coarse + complement @ (effective - closure @ coarse)
        jac = None
        if tangent:
            sc, sf = self.port @ self.z, self.port @ complement
            rc = lu_solve(factor, (sc - sf @ closure).T, trans=1, check_finite=False).T
            rf = lu_solve(factor_ff, (sf - rc @ acf).T, trans=1, check_finite=False).T
            receiver_field = rc @ self.zh + rf @ complement_h
            field = self.incident + self.green(current)
            jac = receiver_field[:, None, :] * field.T[None, :, :]
        return self.port @ current, current, jac

    def gmres(self, x, steps):
        b = x[:, None] * self.incident
        beta = norm(b)
        if beta == 0:
            raise RuntimeError("GMRES derivative is undefined at this zero-RHS snapshot")
        shape = b.shape
        flat = b.size
        v = np.empty((steps, flat), complex)
        w = np.empty_like(v)
        gv = np.empty((steps, *shape), complex)
        h = np.zeros((steps, steps), complex)
        v[0] = b.ravel() / beta
        for k in range(steps):
            gv[k] = self.green(v[k].reshape(shape))
            w[k] = v[k] - (x[:, None] * gv[k]).ravel()
            if k == steps - 1:
                break
            next_vector = w[k].copy()
            for _ in range(2):
                for j in range(k + 1):
                    part = np.vdot(v[j], next_vector)
                    h[j, k] += part
                    next_vector -= part * v[j]
            h[k + 1, k] = norm(next_vector)
            if abs(h[k + 1, k]) <= 1e-12:
                raise RuntimeError("GMRES happy breakdown requires a derivative contract for the shortened prefix")
            v[k + 1] = next_vector / h[k + 1, k]
        # The W columns are A times the orthonormal Krylov basis.
        coeff, _, _, _ = np.linalg.lstsq(w.T, b.ravel(), rcond=None)
        current = (coeff @ v).reshape(shape)
        residual = (b.ravel() - coeff @ w).reshape(shape)
        return self.port @ current, current, (beta, v, gv, w, h, coeff, residual)

    def gmres_jac(self, x, state):
        beta, v, gv, w, h, coeff, residual = state
        steps, n, sources = gv.shape
        # Differentiate an equivalent Krylov basis holding nominal Arnoldi
        # scales and combinations fixed. The changed basis spans the same space.
        port_adj = coeff[:, None, None] * self.port[None, :, :]
        direct = np.zeros((self.port.shape[0], sources, n), complex)
        for k in reversed(range(1, steps)):
            row = port_adj[k] / h[k, k - 1]
            direct -= row[:, None, :] * gv[k - 1].T[None, :, :]
            port_adj[k - 1] += row - self.row_xg(row, x)
            port_adj[:k] -= h[:k, k - 1, None, None] * row
        direct += port_adj[0, :, None, :] * self.incident.T[None, :, :] / beta

        def pullback(weight, coordinates, green_vector):
            # Transpose (without conjugation) of δ(A V coordinates).
            a_weight = weight - self.green(x[:, None] * weight)
            adjoint = coordinates[:, None, None] * a_weight[None, :, :]
            answer = -(weight * green_vector).sum(axis=1)
            for k in reversed(range(1, steps)):
                dual = adjoint[k] / h[k, k - 1]
                answer -= (dual * gv[k - 1]).sum(axis=1)
                adjoint[k - 1] += dual - self.green(x[:, None] * dual)
                adjoint[:k] -= h[:k, k - 1, None, None] * dual
            answer += (adjoint[0] * self.incident).sum(axis=1) / beta
            return answer

        gcur = np.einsum("k,kns->ns", coeff, gv, optimize=True)
        normal_rhs = np.empty((steps, n), complex)
        for k in range(steps):
            weight = w[k].reshape(n, sources).conj()
            unit = np.zeros(steps)
            unit[k] = 1.
            first = (weight * self.incident).sum(axis=1) - pullback(weight, coeff, gcur)
            second = pullback(residual.conj(), unit, gv[k]).conj()
            normal_rhs[k] = first + second
        dy = np.linalg.solve(w.conj() @ w.T, normal_rhs)
        basis_ports = np.einsum("rn,kns->rsk", self.port, v.reshape(steps, n, sources), optimize=True)
        return direct + basis_ports @ dy


def whiten(x, scale):
    flat = x.reshape(-1, x.shape[-1]) if x.ndim == 3 else x.ravel()
    return scale * np.concatenate((flat.real, flat.imag), axis=0)


def whitened_fd(forward, chi, directions, scale, jacobian, name):
    center = forward(chi)[0]
    rows = []
    for index, direction in enumerate(directions):
        exact = jacobian @ direction
        for eps in (4e-5, 1e-5):
            coarse = forward(chi + eps * direction)[0]
            fine = forward(chi + 2 * eps * direction)[0]
            fd = whiten((-3 * center + 4 * coarse - fine) / (2 * eps), scale)
            rows.append(dict(method=name, direction=index, epsilon=eps, reference_norm=norm(exact),
                             absolute_error=norm(fd - exact), relative_error=norm(fd - exact) / max(norm(exact), 1e-30)))
    return rows


def update(chi, jac, residual, alpha):
    normal = jac.T @ jac
    normal.flat[::len(chi) + 1] += (2 / alpha)**2
    step = cho_solve(cho_factor(normal, check_finite=False), -(jac.T @ residual), check_finite=False)
    step *= min(1., alpha / max(norm(step), 1e-30))
    return np.clip(chi + step, 0., 6.) - chi


def prepare(row, metadata, files, args):
    model = load_model(files["public"])
    initialization = start_time()
    engine = Physical(model)
    basis_wall, basis_cpu = timing(initialization)
    view = metadata["view"]
    scale = np.sqrt(2) / model.noise_sigma
    m = model.size
    chi = row
    xstep = 0.10 * np.sqrt(m)
    sci_rng = np.random.default_rng(2026120301)
    directions = sci_rng.standard_normal((2, m))
    for direction in directions:
        direction[chi < 1e-3] = abs(direction[chi < 1e-3])
        direction[chi > 6 - 1e-3] = -abs(direction[chi > 6 - 1e-3])
        direction /= np.max(abs(direction))
        assert np.all((chi + 8e-5 * direction >= 0) & (chi + 8e-5 * direction <= 6))
    with np.load(files["public"]) as public:
        measured = public["Y"]
    with np.load(files["truth"]) as offline:
        true = offline["chi_true"].reshape(-1)
        support = offline["support_fraction"].reshape(-1) >= .5
        full_clean = offline["Y_clean"]
        full_rx = offline["receivers_xy"]
        full_tx = offline["source_angles"]
    hold_model = None
    if view.endswith("__half"):
        hold_rx = np.array([not np.any(np.linalg.norm(model.rx_xy - p, axis=1) < 1e-10) for p in full_rx])
        hold_tx = np.array([not np.any(abs(model.tx_angles - a) < 1e-10) for a in full_tx])
        hold_clean = full_clean[np.ix_(hold_rx, hold_tx)]
        hold_model = CoarseTM(model.n, model.width, model.k, full_tx[hold_tx], full_rx[hold_rx])
    exact_start = start_time()
    full_ports, full_current, _ = engine.exact(chi, False)
    exact_forward_time = timing(exact_start)
    exact_tangent_start = start_time()
    field = model.solve(chi)
    full_jac = whiten(model.jacobian(chi, field), scale)
    exact_tangent_time = timing(exact_tangent_start)
    factor_full, singular, vectors = svd(full_jac, full_matrices=False, check_finite=False)
    full_r = whiten(full_ports - measured, scale)
    good = singular * xstep > 2
    weak = good & (singular * xstep <= 10)
    weak_vectors = vectors[weak]
    if len(weak_vectors):
        weak_test = np.clip(chi + xstep * weak_vectors, 0, 6) - chi
        weak_neg = np.clip(chi - xstep * weak_vectors, 0, 6) - chi
    else:
        weak_test = weak_neg = np.empty((0, m))
    noisy_directions = factor_full.T @ full_r
    del factor_full
    exact_delta = update(chi, full_jac, full_r, xstep)
    classical = {"full_lu": lambda x: engine.exact(x, False),
                 "truncated": lambda x: engine.projected(x, 0),
                 "feedback_m2": lambda x: engine.projected(x, 2)}
    rank = engine.z.shape[1]
    budget = 2 * (rank + model.incident.shape[1])
    gmres_steps = budget // model.incident.shape[1]
    classical["global_gmres"] = lambda x: engine.gmres(x, gmres_steps)
    ns, nr = model.incident.shape[1], model.port.shape[0]
    total_budget = budget + 2 * nr + ns
    gmres_total_steps = max(k for k in range(1, gmres_steps + 1)
                            if k * ns + (k - 1) * nr + 2 * k * k * ns <= total_budget)
    classical["global_gmres_total"] = lambda x: engine.gmres(x, gmres_total_steps)
    classical["exact_schur"] = lambda x: engine.exact_schur(x, False)
    spectra = dict(reference=singular, chi=chi, chi_true=true, exact_delta=exact_delta, weak_mask=weak, ref_residual_projection=noisy_directions)
    metrics, directions_out, fd_out = [], [], []
    for method, forward in classical.items():
        if method not in args.methods:
            continue
        if method == "exact_schur":
            tick = start_time()
            fj, current, candidate = engine.exact_schur(chi, True)
            forward_wall, forward_cpu = timing(tick)
            tangent_wall = tangent_cpu = np.nan
            forward_rhs = 0
            tangent_rhs = ns
            j = whiten(candidate, scale)
            candidate_s = svdvals(j, check_finite=False)
            delta = update(chi, j, whiten(fj - measured, scale), xstep)
        elif method == "full_lu":
            j = full_jac
            fj, current = full_ports, full_current
            forward_wall, forward_cpu = exact_forward_time
            tangent_wall, tangent_cpu = exact_tangent_time
            forward_rhs = tangent_rhs = 0
            delta = exact_delta
            candidate_s = singular
        else:
            before = engine.green_rhs
            tick = start_time()
            fj, current, state = forward(chi)
            forward_wall, forward_cpu = timing(tick)
            forward_rhs = engine.green_rhs - before
            tick = start_time()
            before = engine.green_rhs
            jac = engine.gmres_jac(chi, state) if method.startswith("global_gmres") else engine.projected_jac(chi, state)
            j = whiten(jac, scale)
            tangent_wall, tangent_cpu = timing(tick)
            tangent_rhs = engine.green_rhs - before
            candidate_s = svdvals(j, check_finite=False)
            delta = update(chi, j, whiten(fj - measured, scale), xstep)
        if method == "feedback_m2":
            assert forward_rhs == budget
        if method == "global_gmres":
            assert forward_rhs <= budget
        if method == "global_gmres_total":
            assert forward_rhs + tangent_rhs <= total_budget
        for fd in whitened_fd(forward, chi, directions, scale, j, method):
            fd_out.append(metadata | fd)
        spectra[method] = candidate_s
        spectra[method + "_delta"] = delta
        actual_port = model.forward(chi + delta)[0]
        true_error = chi + delta - true
        current_error = norm(current - full_current)
        fit_v = j @ vectors.T
        ref_v = full_jac @ vectors.T
        cand_per_mode = np.linalg.norm(fit_v, axis=0)
        abs_per_mode = np.linalg.norm(fit_v - ref_v, axis=0) * xstep
        projection = (fit_v * ref_v).sum(axis=0) / np.maximum(singular, 1e-28)
        ratios = (cand_per_mode / np.maximum(singular, 1e-28))**2
        plausible = np.linalg.norm(j @ weak_test.T, axis=0)
        plausible_neg = np.linalg.norm(j @ weak_neg.T, axis=0)
        plausible_err = np.linalg.norm((j - full_jac) @ weak_test.T, axis=0)
        plausible_neg_err = np.linalg.norm((j - full_jac) @ weak_neg.T, axis=0)
        spectra[method + "_reference_mode_norm"] = cand_per_mode
        spectra[method + "_reference_mode_signed"] = projection
        spectra[method + "_reference_mode_absolute_error"] = abs_per_mode
        for jj, idx in enumerate(np.flatnonzero(weak)):
            directions_out.append(metadata | dict(
                method=method, mode_index=idx, reference_signal=singular[idx] * xstep,
                candidate_signal=cand_per_mode[idx] * xstep, signed_signal=projection[idx] * xstep,
                curvature_ratio=ratios[idx], absolute_error=abs_per_mode[idx],
                clipped_pos_step=norm(weak_test[jj]), clipped_pos_signal=plausible[jj],
                clipped_pos_error=plausible_err[jj], clipped_neg_step=norm(weak_neg[jj]),
                clipped_neg_signal=plausible_neg[jj], clipped_neg_error=plausible_neg_err[jj]))
        metrics.append(metadata | dict(
            method=method, rank=rank, n_src=model.incident.shape[1], n_rx=model.port.shape[0], gmres_steps=gmres_total_steps if method == "global_gmres_total" else gmres_steps,
            noise_sigma=model.noise_sigma, setup_green_rhs=rank, setup_wall=basis_wall, setup_cpu=basis_cpu,
            forward_green_rhs=forward_rhs, tangent_green_rhs=tangent_rhs, forward_cpu=forward_cpu,
            forward_wall=forward_wall, tangent_wall=tangent_wall, tangent_cpu=tangent_cpu,
            port_error_white=norm(whiten(fj - full_ports, scale)),
            port_error_relative=norm(fj - full_ports) / max(norm(full_ports), 1e-30),
            current_error_relative=current_error / max(norm(full_current), 1e-30),
            state_residual_relative=norm(current - chi[:, None] * (model.incident + model.G(current))) /
                max(norm(chi[:, None] * model.incident), 1e-30),
            jac_relative_error=norm(j - full_jac) / norm(full_jac),
            detected_modes=int(good.sum()), weak_modes=int(weak.sum()),
            weak_lost=int((cand_per_mode[weak] * xstep < 2).sum()),
            weak_signed_lost=int((projection[weak] * xstep < 2).sum()),
            weak_median_error=float(np.median(abs_per_mode[weak])) if weak.any() else np.nan,
            subnoise_max_absolute_error=float(abs_per_mode[~good].max(initial=0)),
            weak_median_curvature=float(np.median(ratios[weak])) if weak.any() else np.nan,
            gradient_angle=angle(j.T @ whiten(fj - measured, scale), full_jac.T @ full_r),
            gradient_angle_same_residual=angle(j.T @ full_r, full_jac.T @ full_r),
            delta_norm=norm(delta), delta_absolute_error=norm(delta - exact_delta),
            delta_relative_error=norm(delta - exact_delta) / max(norm(exact_delta), 1e-30),
            delta_angle=angle(delta, exact_delta), start_fit_white=norm(full_r),
            end_fit_white=norm(whiten(actual_port - measured, scale)),
            material_l2=norm(true_error) / norm(true), start_material_l2=norm(chi - true) / norm(true),
            inside_rmse=norm(true_error[support]) / np.sqrt(support.sum()),
            background_rmse=norm(true_error[~support]) / np.sqrt((~support).sum()),
            held_rx_src_fit_rel=(norm(hold_model.forward(chi + delta)[0] - hold_clean) / norm(hold_clean))
                if hold_model else np.nan))
    return metrics, directions_out, fd_out, spectra


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "spectra"
    archive.mkdir(exist_ok=True)
    records, weak_modes, fd = [], [], []
    paths = sorted((PARENT / "data" / "public").glob("*.npz"))
    for public in paths:
        view = public.stem
        if args.views and view not in args.views:
            continue
        case = view.split("__")[0]
        paths = dict(public=public, truth=PARENT / "data" / "private" / f"{case}.npz")
        with np.load(PARENT / "runs" / f"{view}__cie_hard.npz") as saved:
            previous = saved["chi"]
        with np.load(paths["truth"]) as saved:
            truth = saved["chi_true"].reshape(-1)
        for tag in args.snapshots:
            actual = truth if tag == "truth" else previous[int(tag)]
            print(f"{view} {tag}", flush=True)
            rows, weak_rows, fd_rows, spectral = prepare(actual, dict(view=view, snapshot=tag), paths, args)
            records += rows
            weak_modes += weak_rows
            fd += fd_rows
            np.savez_compressed(archive / f"{view}__{tag}.npz", **spectral)
            write_csv(output / "metrics.csv", records)
            write_csv(output / "weak_modes.csv", weak_modes)
            write_csv(output / "fd.csv", fd)
            print("  J errors " + " ".join(f"{r['method']}={r['jac_relative_error']:.4g}" for r in rows), flush=True)
    (output / "environment.json").write_text(json.dumps(dict(python=sys.version, numpy=np.__version__,
        scipy=scipy.__version__, hardware=platform.platform(), args=sys.argv, cases=len(records)//len(args.methods)), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshots", nargs="+", default=["50", "200", "truth"])
    parser.add_argument("--views", nargs="+")
    parser.add_argument("--methods", nargs="+", default=["full_lu", "truncated", "feedback_m2", "global_gmres"],
                        choices=["full_lu", "truncated", "feedback_m2", "global_gmres", "global_gmres_total", "exact_schur"])
    run(parser.parse_args())
