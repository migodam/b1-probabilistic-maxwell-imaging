"""Check Schur ports and conditional Debye information on a frozen blind state."""

import argparse
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.linalg import lstsq, svd
from scipy.ndimage import binary_dilation, gaussian_filter, generate_binary_structure, label

from review_fine import HERE, PROJECT, norm
from review_paths import real_ports

sys.path.insert(0, str(HERE.parent / "multifrequency_loss_dispersion_20261202"))
from design import EPS0, H, IMAGE_SHAPE, SCALE_X, TAU, ImageBasis
from roi_wave import WindowWave
from wave import Wave


def spectrum(frequency):
    omega = 2*np.pi*np.asarray(frequency)*1e9
    pole = 1/(1-1j*omega*TAU)
    return SCALE_X["debye"] * np.column_stack((np.ones_like(omega), pole, 1j/(omega*EPS0)))


def host_at_state(material):
    field = gaussian_filter(material.reshape(IMAGE_SHAPE).real, .75, mode="nearest")
    threshold = max(.85, .55*np.percentile(field, 98))
    regions, _ = label(field >= threshold, generate_binary_structure(2, 2))
    kept = np.flatnonzero(np.bincount(regions.ravel())[1:] >= 5)+1
    halo = binary_dilation(np.isin(regions, kept), structure=generate_binary_structure(2, 1))
    valid = .008 <= halo.mean() <= .45
    return halo.ravel() & valid, float(threshold), bool(valid)


def array_white(matrix, noise_sigma):
    return np.sqrt(2)/noise_sigma * np.concatenate((matrix.real, matrix.imag), axis=0)


def conditional(matrix, target):
    if not matrix.shape[1]:
        return target.copy(), 0, target.copy(), 0
    rcond = np.finfo(float).eps * max(matrix.shape)
    x, _, rank, _ = lstsq(matrix, target, cond=rcond, lapack_driver="gelsd")
    exact = target - matrix @ x
    left, s, _ = svd(matrix, full_matrices=False, lapack_driver="gesvd", check_finite=False)
    keep = (s >= 1) & (s > rcond*s[0])
    selected = target-left[:, keep] @ (left[:, keep].T @ target)
    return exact, int(rank), selected, int(keep.sum())


def observe(run_root, report, arrays):
    name, method = "closed_shell_debye__h50", "joint_debye"
    with np.load(run_root/"runs"/f"{name}__{method}.npz", allow_pickle=False) as run:
        history, cost = run["coefficients"], run["paid"]
        index = len(history)-1
        coeff = history[index].copy()
    with np.load(run_root/"data/public"/f"{name}.npz", allow_pickle=False) as archive:
        data = dict(archive)
    with np.load(run_root/"data/private/closed_shell_geometry.npz", allow_pickle=False) as archive:
        weak = archive["frac"][1]
    frequencies = data["frequencies_ghz"]
    sigma, amplitude = float(data["noise_sigma"]), float(data["amplitude"])
    sources, receivers = data["train_tx"], data["train_rx"]
    material_columns = spectrum(frequencies)
    q_coef = material_columns @ coeff.reshape(3, -1)
    host, threshold, valid = host_at_state(q_coef[0])
    raw_spectra = np.stack((material_columns.real, material_columns.imag), axis=1).reshape(-1, 3)
    eig, vec = np.linalg.eigh(raw_spectra.T @ raw_spectra)
    # Polar orthonormalization in the same stacked chi norm as the parent's QR.
    normalized = (raw_spectra @ ((vec/np.sqrt(eig)) @ vec.T)).reshape(len(frequencies), 2, 3)
    normalized = normalized[:, 0] + 1j*normalized[:, 1]
    block_d = 2*len(sources)*len(receivers)
    shared, free = np.empty((len(frequencies)*block_d, 3*host.sum())), []
    target, residual, cross_checks, frozen = [], [], [], {}
    for i, frequency in enumerate(frequencies):
        full = Wave(frequency, step=H)
        basis = ImageBasis(full)
        assert weak.shape == (full.n,)
        np.testing.assert_array_equal(basis.ids, np.sort(basis.ids))
        window = WindowWave(full, basis.ids)
        q = basis.to_nodes(q_coef[i])
        start = process_time()
        yw, ew, dw = window.solve(q, derivative_indices=basis.ids)
        window_cpu = process_time()-start
        if frequency in (.5, 1.6, 3.0):
            start = process_time()
            yf, ef, df = full.solve(q, derivative_indices=basis.ids)
            full_cpu = process_time()-start
            port_error = norm(yw-yf)/norm(yf)
            state_error = norm(ew-ef[basis.ids])/norm(ef[basis.ids])
            tangent_error = norm(dw-df)/norm(df)
            row = dict(frequency_ghz=float(frequency), port_relative_l2=port_error, field_relative_l2=state_error,
                       tangent_relative_l2=tangent_error, cpu_window_s=window_cpu, cpu_full_s=full_cpu)
            assert max(port_error,state_error,tangent_error) < 1e-9, row
            frozen[f"full_ports_{i}"] = amplitude*yf
            frozen[f"window_ports_{i}"] = amplitude*yw
            if frequency == 1.6:
                v = material_columns[i, 1] * weak
                tangent = df @ v[basis.ids]
                h = 1e-4
                plus = full.solve(q+h*v)[0]
                minus = full.solve(q-h*v)[0]
                fd_error = norm((plus-minus)/(2*h)-tangent)/norm(tangent)
                assert fd_error < 1e-6, fd_error
                row["full_domain_centered_difference_relative_l2"] = fd_error
            cross_checks.append(row)

        d = amplitude * dw[np.ix_(receivers, sources, np.arange(len(basis.ids)))]
        block = basis.to_tangent(d)[:, host]
        nuisance = np.hstack(tuple(block*c for c in normalized[i]))
        shared[i*block_d:(i+1)*block_d] = array_white(nuisance, sigma)
        free.append(array_white(np.column_stack((block, 1j*block)), sigma))
        test_dir = material_columns[i, 1]*weak[basis.ids]
        target.append(real_ports(d @ test_dir)*np.sqrt(2)/sigma)
        residual.append(real_ports(amplitude*yw[np.ix_(receivers, sources)]-data["Y"][i])*np.sqrt(2)/sigma)
        print(f"Checked {frequency:.2f} GHz", flush=True)
    y, r = np.concatenate(target), np.concatenate(residual)
    exact_s, rank_es, selected_s, rank_ss = conditional(.25*shared, y)
    bands = [conditional(.25*m, v) for m, v in zip(free, target, strict=True)]
    exact_f = np.concatenate([a[0] for a in bands])
    selected_f = np.concatenate([a[2] for a in bands])
    assert norm(exact_f) <= norm(exact_s)+1e-7, (norm(exact_f), norm(exact_s))

    def derived(e_s, e_f, rank_s, rank_f):
        return dict(shared_d=norm(e_s), free_d=norm(e_f), shared_rank=rank_s, free_rank=rank_f,
                    shared_fraction=norm(e_s)/norm(y), free_fraction=norm(e_f)/norm(y))

    exact = derived(exact_s, exact_f, rank_es, sum(a[1] for a in bands))
    selected = derived(selected_s, selected_f, rank_ss, sum(a[3] for a in bands))
    out = dict(observation=name, run=method, state_index=index, paid=cost[index].tolist(),
               inverse_grid_m=H, compared_ports="all 24 receive x 12 source complex ports",
               host_cells=int(host.sum()), host_threshold=threshold, host_valid=valid, operator_checks=cross_checks,
               exact=exact, selected=selected, unprojected_d=norm(y), raw_signed_z=-float(r@y)/norm(y),
               selected_shared_signed_z=-float(r@selected_s)/max(norm(selected_s),1e-250),
               selected_free_signed_z=-float(r@selected_f)/max(norm(selected_f),1e-250))
    report.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(arrays, **frozen, weak_template=y, raw_whitened_residual=r,
                        exact_shared=exact_s, exact_free=exact_f, selected_shared=selected_s, selected_free=selected_f,
                        host_mask=host)
    return out


def compare_score(review, official):
    case_score = official["observations"][review["observation"]] if "observations" in official else official
    ref = case_score["conditional"]
    paired = [i for i in ref if i["method"] == review["run"] and i["index"] == review["state_index"]][0]
    compiled = {"numeric_max_abs": 0.0}
    for section in ("exact", "selected"):
        for key, value in review[section].items():
            expected = paired[section][key]
            np.testing.assert_allclose(value, expected, atol=1e-6, rtol=1e-9)
            compiled["numeric_max_abs"] = max(compiled["numeric_max_abs"], abs(value-expected))
    for key in ("host_cells", "host_valid", "unprojected_d", "raw_signed_z", "selected_shared_signed_z", "selected_free_signed_z"):
        np.testing.assert_allclose(review[key], paired[key], atol=1e-6, rtol=1e-9)
        compiled["numeric_max_abs"] = max(compiled["numeric_max_abs"], abs(int(review[key])-int(paired[key]))
                                           if key == "host_valid" else abs(review[key]-paired[key]))
    return compiled


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=PROJECT/".artifacts"/HERE.name/"multi")
    cli.add_argument("--report", type=Path, default=HERE/"results"/"review_multiband.json")
    cli.add_argument("--arrays", type=Path, default=PROJECT/".artifacts"/HERE.name/"review"/"review_multiband.npz")
    cli.add_argument("--compare", type=Path)
    args = cli.parse_args()
    if args.compare:
        review = json.loads(args.report.read_text())
        review["comparison_against_stage_scorer"] = compare_score(review, json.loads(args.compare.read_text()))
        args.report.write_text(json.dumps(review, indent=2)+"\n")
    else:
        observe(args.root, args.report, args.arrays)
