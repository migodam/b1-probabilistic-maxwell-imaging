"""Offline original-Maxwell differential and training/held-out field audits."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from observations import CASES, HELD, KS, SEEDS, TRAIN, load, model_for, noise


FILTERS = (0.01, 0.05, 0.10)
BLOCK = 128
ENDPOINT_METHODS = ("tsom", "cie")


def norm(values):
    return float(np.linalg.norm(values))


def real_data(values):
    values = values.ravel()
    return np.r_[values.real, values.imag]


def relative_columns(residual, right_hand_side):
    error = np.linalg.norm(residual, axis=0)
    scale = np.linalg.norm(right_hand_side, axis=0)
    return error / np.maximum(scale, np.finfo(float).tiny)


def readout(model, x, fine_waves, measured):
    started = time.perf_counter()
    factors, right_hand_sides = model.state_factorizations, model.state_rhs
    wave, current, field = model.forward(x)
    rhs = x[:, None] * model.incident
    residual = current - rhs - x[:, None] * model.G(current)
    received_error = relative_columns(residual, rhs)
    reference_residual = float(received_error.max())
    return wave, field, dict(
        train_to_fine_clean=norm(wave[TRAIN] - fine_waves[TRAIN]) / norm(fine_waves[TRAIN]),
        train_to_inversion_data=norm(wave[TRAIN] - measured) / norm(measured),
        held_to_fine_clean=norm(wave[HELD] - fine_waves[HELD]) / norm(fine_waves[HELD]),
        max_original_VIE_relative_residual=reference_residual,
        original_VIE_relative_residuals=received_error.tolist(),
        original_VIE_pass=reference_residual < 1e-9,
        material_nonzero_cells=int(np.count_nonzero(x)),
        solver="complex128 support LU",
        state_factorizations=model.state_factorizations - factors,
        state_rhs=model.state_rhs - right_hand_sides,
        fft_audit_columns=model.incident.shape[1],
        wall_s=time.perf_counter() - started,
    )


def jacobian_blocks(source_field, receiver_field, ratio):
    """Stream columns of the real tangent without storing the dense Jacobian.

    Reciprocity gives D F(x)[v]_{rs} = sum_i E_rx[i,r] E_tx[i,s] v[i].
    Neither field is conjugated here. Real material is paired with stacked
    real and imaginary port data before forming any Gram or adjoint action.
    """
    for begin in range(0, len(source_field), BLOCK):
        cells = slice(begin, begin + BLOCK)
        values = np.einsum("ir,is->rsi", receiver_field[cells], source_field[cells])
        values = values.reshape(-1, values.shape[-1])
        yield cells, ratio * np.concatenate((values.real, values.imag), axis=0)


def static_reference(model, obs):
    x, y = obs["x"], obs["y"]
    train, sx, sy = y[TRAIN], norm(x), norm(y[TRAIN])
    started = time.perf_counter()
    truth_wave, truth_field, truth_readout = readout(model, x, y, train)
    state_seconds = time.perf_counter() - started
    factor_count, rhs_count = model.state_factorizations, model.state_rhs
    source = truth_field[:, TRAIN[1]]
    receiver_rhs = model.port[TRAIN[0]].T
    receiver = model.solve(x, receiver_rhs)
    receiver_error = receiver - receiver_rhs - model.G(x[:, None] * receiver)
    reciprocity_residual = float(relative_columns(receiver_error, receiver_rhs).max())
    reference_state = dict(
        reference_current_to_proj_fine=norm(x[:, None] * source - obs["j"][:, TRAIN[1]]) / norm(obs["j"][:, TRAIN[1]]),
        reference_field_to_proj_fine=norm(source - obs["e"][:, TRAIN[1]]) / norm(obs["e"][:, TRAIN[1]]),
        receive_reciprocity_original_VIE_residual=reciprocity_residual,
        tangent_extra_factorizations=model.state_factorizations - factor_count,
        tangent_extra_state_rhs=model.state_rhs - rhs_count,
    )
    # Audit the two-way formula with the differentiated original forward solve,
    # including an all-cell material direction outside the true support.
    direction = np.random.default_rng(712).standard_normal(len(x))
    direction /= norm(direction)
    direct = model.forward_tangent(x, direction, source)[TRAIN[0]]
    reciprocal = receiver.T @ (source * direction[:, None])
    reference_state["literal_tangent_reciprocity_relative_error"] = norm(direct - reciprocal) / norm(direct)

    gram_start = time.perf_counter()
    data_size = 2 * train.size
    gram = np.zeros((data_size, data_size))
    for _, block in jacobian_blocks(source, receiver, sx / sy):
        gram += block @ block.T
    gram_seconds = time.perf_counter() - gram_start
    eig_start = time.perf_counter()
    eigenvalue, vectors = eigh(gram, overwrite_a=True, check_finite=False, driver="evd")
    eig_seconds = time.perf_counter() - eig_start
    max_lam = float(eigenvalue[-1])
    gram_numerical_floor = 100 * np.finfo(float).eps * max_lam
    singular = np.sqrt(np.maximum(eigenvalue, 0.))
    eta = np.column_stack([real_data(noise(seed, train.shape)) for seed in SEEDS])
    eta_modes = vectors.T @ eta
    responses = np.empty((len(x), len(FILTERS), len(SEEDS)))
    spectra = []
    reg_rhs = []
    for rel in FILTERS:
        damping = rel * singular[-1]
        shifted = np.maximum(eigenvalue, 0.) + damping**2
        reg_rhs.append(vectors @ (eta_modes / shifted[:, None]))
        unexplained = damping**2 / shifted[:, None] * eta_modes
        spectra.append(dict(relative_damping=rel, damping=float(damping),
                            worst_static_inverse_gain=float(np.max(singular / shifted)),
                            noise_unexplained_relative=np.linalg.norm(unexplained, axis=0).tolist()))
    stacked_rhs = np.concatenate(reg_rhs, axis=1)
    for cells, block in jacobian_blocks(source, receiver, sx / sy):
        responses[cells] = (block.T @ stacked_rhs).reshape(-1, len(FILTERS), len(SEEDS))
    for index, row in enumerate(spectra):
        row["same_noise_material_gain"] = np.linalg.norm(responses[:, index], axis=0).tolist()
    result = dict(
        tangent_anchor="known projected 64² material; offline only",
        shape=[data_size, len(x)],
        normalization="real stacked Y derivative times ||x_ref||/||Y_96_clean||",
        data_order="real(receivers x sources row-major), imaginary(same)",
        truth_readout=truth_readout, **reference_state,
        gram_seconds=gram_seconds, gram_eigensolve_seconds=eig_seconds,
        grams_smallest_roundoff_eigenvalue=float(eigenvalue[0]),
        gram_relative_reported_floor=float(np.sqrt(gram_numerical_floor / max_lam)),
        singular_max=float(singular[-1]),
        singular_count_above_relative_threshold={str(rel): int(np.count_nonzero(singular > rel * singular[-1]))
                                                 for rel in (*FILTERS, 1e-3, 1e-5)},
        noise_seeds=SEEDS, filters=spectra,
        truth_state_s=state_seconds, total_static_s=time.perf_counter() - started,
    )
    arrays = dict(singular_values=singular[::-1], source=source, receiver=receiver, eta=eta,
                  static_inverse_response=responses, truth_wave=truth_wave)
    return result, arrays


def endpoints(model, obs, root, case, arrays):
    rows, waves, labels, tangent_inputs, compare_at = [], [], [], [], []
    y, x = obs["y"], obs["x"]
    sx, sy = norm(x), norm(y[TRAIN])
    for method in ENDPOINT_METHODS:
        directory = root / "runs" / case / method
        with np.load(directory / "clean.npz", allow_pickle=False) as reference:
            x_clean = reference["x"]
            y_clean = reference["Y"]
        wave, _, row = readout(model, x_clean[-1], y, y_clean)
        rows.append(dict(method=method, data="clean", **row))
        labels.append(f"{method}_clean")
        waves.append(wave)
        for seed in SEEDS:
            with np.load(directory / f"noise1_seed{seed}.npz", allow_pickle=False) as noisy:
                noisy_x, measured = noisy["x"], noisy["Y"]
            if seed == SEEDS[0]:
                wave, _, row = readout(model, noisy_x[-1], y, measured)
                rows.append(dict(method=method, data="noise_1pct", seed=seed, **row))
                labels.append(f"{method}_noise1_seed{seed}")
                waves.append(wave)
            eps = norm(measured - y_clean) / sy
            for k in (*KS, len(x_clean) - 1):
                tangent_inputs.append((noisy_x[k] - x_clean[k]) / (sx * eps))
                compare_at.append((method, seed, k))

    dx = np.column_stack(tangent_inputs)
    ty = np.zeros((arrays["eta"].shape[0], len(compare_at)))
    for cells, block in jacobian_blocks(arrays["source"], arrays["receiver"], sx / sy):
        ty += block @ dx[cells]
    comparisons = []
    for i, (method, seed, k) in enumerate(compare_at):
        seed_index = SEEDS.index(seed)
        gain_x, gain_data = norm(dx[:, i]), norm(ty[:, i])
        eta = arrays["eta"][:, seed_index]
        static = arrays["static_inverse_response"][:, :, seed_index]
        comparisons.append(dict(
            method=method, seed=seed, k=k, observed_material_gain=gain_x,
            tangent_wave_over_measurement_noise=gain_data,
            effective_tangent_sensitivity=gain_data / max(gain_x, np.finfo(float).tiny),
            tangent_noise_mismatch=norm(ty[:, i] - eta),
            normalized_alignment_with_static_inverse=(
                static.T @ dx[:, i] / np.maximum(np.linalg.norm(static, axis=0) * gain_x, np.finfo(float).tiny)
            ).tolist(),
        ))
    return dict(endpoints=rows, dynamic_vs_static=comparisons), dict(
        endpoint_waves=np.stack(waves), endpoint_labels=np.asarray(labels),
    )


def run(root, case, audit_endpoints):
    obs = load(root / "observations", case)
    start = time.perf_counter()
    model = model_for(obs, all_ports=True)
    setup = time.perf_counter() - start
    folder = root / "physical"
    folder.mkdir(parents=True, exist_ok=True)
    json_path, array_path = folder / f"{case}.json", folder / f"{case}.npz"
    if audit_endpoints and json_path.exists() and array_path.exists():
        result = json.loads(json_path.read_text())
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = dict(archive)
    else:
        result, arrays = static_reference(model, obs)
        result.update(case=case, coarse_model_setup_s=setup)
    if audit_endpoints:
        summary, raw = endpoints(model, obs, root, case, arrays)
        result.update(summary, endpoint_model_setup_s=setup)
        arrays.update(raw)
    partial = array_path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(array_path)
    partial = json_path.with_suffix(".partial.json")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.replace(json_path)
    print(case, "static coarse-vs-fine error", result["truth_readout"]["train_to_fine_clean"],
          "direct tangent error", result["literal_tangent_reciprocity_relative_error"],
          "top tangent singular value", result["singular_max"],
          "full-wave endpoints", len(result.get("endpoints", [])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--endpoints", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.case, args.endpoints)
