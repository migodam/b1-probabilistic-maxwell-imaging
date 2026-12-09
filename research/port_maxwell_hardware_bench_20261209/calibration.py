"""Reciprocal five-shunt calibration and measured downstream embedding.

One frequency at a time. Admittances are normalized by R0 and impedances
by 1/R0. Waves are complex S parameters at the common real reference R0.
The fast chart seed follows report V5.1 Eq. (3), with the congruence written
directly in the finite reciprocal chart used by the adaptive benchmark.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular, sqrtm, svd
from scipy.optimize import least_squares, linear_sum_assignment


def _sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def _upper_symmetric(matrix):
    return np.triu(matrix) + np.triu(matrix, 1).swapaxes(-1, -2)


def _pack(complex_values):
    """Per observation [real upper, imaginary upper], each in row order."""
    return np.concatenate((complex_values.real, complex_values.imag), axis=-1).ravel()


def _unpack(parameters):
    real, imaginary = np.split(parameters, 2)
    return real + 1j * imaginary


def _real_jacobian(jac):
    real = np.concatenate((jac.real, -jac.imag), axis=-1)
    imaginary = np.concatenate((jac.imag, jac.real), axis=-1)
    return np.concatenate((real, imaginary), axis=-2).reshape(-1, real.shape[-1])


def _matrix_basis(n, upper):
    basis = np.zeros((len(upper[0]), n, n))
    variable = np.arange(len(basis))
    basis[variable, *upper] = 1
    basis[variable, upper[1], upper[0]] = 1
    return basis


def _whitener(covariance, count, m):
    if covariance is None:
        return np.asarray
    covariance = np.asarray(covariance)
    block_size = 2 * m
    size = count * block_size
    if np.iscomplexobj(covariance) or not np.isfinite(covariance).all():
        raise ValueError("Wave covariance must be finite and real.")
    if covariance.shape == (count, block_size, block_size):
        full = np.zeros((size, size))
        for state, block in enumerate(covariance):
            rows = slice(state * block_size, (state + 1) * block_size)
            full[rows, rows] = block
        covariance = full
    if covariance.shape != (size, size):
        raise ValueError("Wave covariance shape disagrees with the independent upper entries.")
    norm = np.max(np.abs(covariance))
    if np.max(np.abs(covariance - covariance.T)) > 1e-10 * norm:
        raise ValueError("Wave covariance must be symmetric.")
    try:
        root = np.linalg.cholesky(_sym(covariance))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Wave covariance must be positive definite.") from exc

    def whiten(values):
        return solve_triangular(root, values, lower=True, check_finite=False)

    return whiten


def _hermitian_floor(matrix):
    return float(np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)[0])


def _normalized_gap(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(singular[-1] / max(1.0, singular[0]))


def _rms(values):
    return float(np.linalg.norm(values) / np.sqrt(values.size))


def _optimizer_diagnostics(result, differences):
    singular = np.linalg.svd(result.jac, compute_uv=False)
    rank_tolerance = np.finfo(float).eps * max(result.jac.shape) * singular[0]
    rank = int(np.count_nonzero(singular > rank_tolerance))
    return {
        "success": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_message": result.message,
        "function_evaluations": int(result.nfev),
        "raw_wave_rms": _rms(differences),
        "raw_wave_rms_by_state": [_rms(row) for row in np.atleast_2d(differences)],
        "weighted_rms_per_real_coordinate": _rms(result.fun),
        "weighted_squared_residual": float(np.dot(result.fun, result.fun)),
        "jacobian_rank": rank,
        "jacobian_parameters": int(result.jac.shape[1]),
        "jacobian_sigma_min": float(singular[-1]),
        "jacobian_sigma_max": float(singular[0]),
        "jacobian_condition": float(singular[0] / singular[-1]) if singular[-1] else np.inf,
        "locally_identifiable": bool(rank == result.jac.shape[1]),
        "residual_degrees_of_freedom": int(result.jac.shape[0] - rank),
    }


@dataclass(frozen=True)
class Chart:
    """W(Y) = a + k (q + Y)^(-1) k^T, with symmetric a and q."""

    a: np.ndarray
    k: np.ndarray
    q: np.ndarray

    def apply(self, y):
        denominator = self.q + y
        return self.a + self.k @ np.linalg.solve(
            denominator, np.broadcast_to(self.k.T, denominator.shape)
        )

    def inverse(self, s):
        denominator = _upper_symmetric(np.asarray(s)) - self.a
        y = self.k.T @ np.linalg.solve(
            denominator, np.broadcast_to(self.k, denominator.shape)
        ) - self.q
        return _sym(y)


def _bridge_signs(bridge_observed, bridge_measured, bridge_ideal):
    """Weighted spectral sign synchronization on the designed bridge graph."""
    n = len(bridge_measured)
    if n == 1:
        return np.ones(1), {"bridge_edge_count": 0, "bridge_disagreeing_edges": 0}
    rows, cols = np.triu_indices(n, 1)
    keep = np.abs(bridge_ideal[rows, cols]) > 1e-12 * np.linalg.norm(bridge_ideal)
    rows, cols = rows[keep], cols[keep]
    weights = np.abs(bridge_measured[rows, cols]) ** 2
    agreement = (bridge_observed[rows, cols] * bridge_measured[rows, cols].conj()).real
    # The sign of each edge comparison gives the pair parity. Its normalized
    # agreement downweights links with weak or severely inconsistent data.
    certainty = np.clip(np.abs(agreement) / np.maximum(weights, 1e-300), 0, 1)
    weights *= certainty
    link = np.zeros((n, n))
    link[rows, cols] = link[cols, rows] = weights
    graph_spectrum = np.linalg.eigvalsh(np.diag(link.sum(axis=1)) - link)
    if graph_spectrum[1] <= 1e-12 * graph_spectrum[-1]:
        raise ValueError("Measured bridge graph has no resolved connected sign frame.")
    link[rows, cols] = link[cols, rows] = weights * np.sign(agreement)
    spectrum, modes = np.linalg.eigh(np.diag(np.abs(link).sum(axis=1)) - link)
    signs = np.where(modes[:, 0] >= 0, 1.0, -1.0)
    signs *= signs[0]
    return signs, {
        "bridge_edge_count": int(len(rows)),
        "bridge_disagreeing_edges": int(np.count_nonzero(
            signs[rows] * signs[cols] * agreement <= 0
        )),
        "bridge_spectral_sign_gap": float((spectrum[1] - spectrum[0]) / graph_spectrum[-1]),
        "bridge_min_edge_certainty": float(certainty.min()),
    }


def _structured_seed(loads, waves, ideal):
    """O(n³) eigenspace and signed-bridge initializer around the measured OFF."""
    n = len(waves[0])
    eye = np.eye(n)
    relative = loads - loads[0]
    # Frobenius projection onto the common scalar shunt direction.
    g1, g2 = np.trace(relative[1:3], axis1=1, axis2=2) / n
    if min(abs(g1), abs(g2), abs(g2 - g1)) <= 1e-12 * max(abs(g1), abs(g2), 1):
        raise ValueError("Scalar shunt projections fail to separate.")
    difference = waves[1:] - waves[0]
    inverse_difference = np.linalg.solve(
        difference, np.broadcast_to(eye, difference.shape)
    )
    p = _sym((inverse_difference[0] - inverse_difference[1]) / (1 / g1 - 1 / g2))
    t = _sym(inverse_difference[0] - p / g1)
    # Invert the similarity in Eq. (3) to compare directly with Y3 labels.
    label_operator = np.linalg.solve((inverse_difference[2] - t).T, p.T).T
    eigenvalues, frame = np.linalg.eig(label_operator)
    labels = np.diag(relative[3])
    assignment = linear_sum_assignment(np.abs(labels[:, None] - eigenvalues[None, :]))[1]
    label_error_over_gap = 0.0
    if n > 1:
        separation = np.abs(labels[:, None] - labels[None, :])
        np.fill_diagonal(separation, np.inf)
        nearest_gap = separation.min(axis=1)
        if nearest_gap.min() == 0:
            raise ValueError("The measured diagonal shunt labels fail to separate.")
        label_error_over_gap = float(np.max(np.abs(eigenvalues[assignment] - labels) / nearest_gap))
        if label_error_over_gap >= 0.5:
            raise ValueError("The measured diagonal shunt labels fail to separate.")
    frame = frame[:, assignment]
    frame_inverse = np.linalg.solve(frame, eye)
    scale_metric = _sym(-frame_inverse @ p @ frame_inverse.T)
    scales = np.sqrt(np.diag(scale_metric).astype(complex))
    if np.min(np.abs(scales)) <= 1e-12 * np.max(np.abs(scales)):
        raise ValueError("The reciprocal frame has an unresolved scale.")
    frame *= scales
    if n == 1:
        signs, bridge = _bridge_signs(relative[4], relative[4], ideal[4] - ideal[0])
    else:
        frame_inverse = np.linalg.solve(frame, eye)
        bridge_congruence = -frame_inverse @ (inverse_difference[3] - t) @ frame_inverse.T
        bridge_observed = _sym(np.linalg.solve(bridge_congruence, eye))
        signs, bridge = _bridge_signs(bridge_observed, relative[4], ideal[4] - ideal[0])
    frame *= signs

    # p = -L L^T and t = -L K^-1, where L = K^-T (Q + Yoff).
    k = -np.linalg.solve(t, frame)
    q_off = _sym(k.T @ frame)
    a = _sym(waves[0] - k @ np.linalg.solve(q_off, k.T))
    diagnostics = {
        "frame_label_error_over_gap": label_error_over_gap,
        "frame_condition": float(np.linalg.cond(frame)),
        "frame_scale_off_diagonal_relative": float(
            np.linalg.norm(scale_metric - np.diag(np.diag(scale_metric))) / np.linalg.norm(scale_metric)
        ),
        **bridge,
    }
    return Chart(a, k, q_off - loads[0]), diagnostics


def _general_seed(loads, waves):
    """Dense O(n⁶) homogeneous LFT SVD, projected onto the reciprocal chart."""
    n = len(waves[0])
    eye = np.eye(n)
    identity = np.eye(n * n)
    # Row-major vec of A Y + B - W C Y - W D, report V5.1 Eq. (2).
    equations = np.concatenate([
        np.hstack((np.kron(eye, y.T), identity, -np.kron(w, y.T), -np.kron(w, eye)))
        / ((1 + np.linalg.norm(y, 2)) * (1 + np.linalg.norm(w, 2)))
        for y, w in zip(loads, waves, strict=True)
    ])
    _, singular, vh = svd(equations, full_matrices=False, lapack_driver="gesvd")
    second = singular[-2]
    if second <= 1e-13 * singular[0]:
        raise ValueError("Actual standards fail to determine a separated homogeneous frame.")
    a, b, c, d = vh[-1].conj().reshape(4, n, n)
    c_inv = np.linalg.solve(c, eye)
    a_inf = _sym(a @ c_inv)
    q = _sym(c_inv @ d)
    residue = c.T @ (b - a_inf @ d)
    scale_squared = np.trace(residue) / n
    if abs(scale_squared) <= 1e-15 * np.linalg.norm(residue):
        raise ValueError("The homogeneous frame has an unresolved reciprocal scaling.")
    diagnostics = {
        "homogeneous_gap": float(second / singular[0]),
        "homogeneous_residual_over_gap": float(singular[-1] / second),
        "homogeneous_reciprocity_defect": float(
            np.linalg.norm(residue - scale_squared * eye) / np.linalg.norm(residue)
        ),
    }
    return Chart(a_inf, np.sqrt(scale_squared) * c_inv.T, q), diagnostics


def _fit_reciprocal(loads, waves, seed, whiten, upper):
    n = len(seed.k)
    basis = _matrix_basis(n, upper)
    gain_basis = np.eye(n * n).reshape(n * n, n, n)
    a_jac = np.broadcast_to(basis[:, *upper].T, (len(loads), len(basis), len(basis)))
    initial = _pack(np.r_[seed.a[upper], seed.q[upper], seed.k.ravel()])

    def unpack(parameters):
        a, q, gain = np.split(_unpack(parameters), [len(basis), 2 * len(basis)])
        return Chart(np.einsum("m,mij->ij", a, basis), gain.reshape(n, n),
                     np.einsum("m,mij->ij", q, basis))

    def residual(parameters):
        predicted = unpack(parameters).apply(loads)
        return whiten(_pack((predicted - waves)[..., *upper]))

    def jacobian(parameters):
        chart = unpack(parameters)
        denominator = chart.q + loads
        left = np.linalg.solve(
            denominator, np.broadcast_to(chart.k.T, denominator.shape)
        ).swapaxes(-1, -2)
        q_jac = -(left[:, None] @ basis @ left[:, None].swapaxes(-1, -2))
        gain_jac = gain_basis @ left[:, None].swapaxes(-1, -2)
        gain_jac = gain_jac + gain_jac.swapaxes(-1, -2)
        complex_jac = np.concatenate(
            (a_jac, q_jac[..., *upper].swapaxes(1, 2), gain_jac[..., *upper].swapaxes(1, 2)),
            axis=-1,
        )
        return whiten(_real_jacobian(complex_jac))

    first = residual(initial)
    result = least_squares(residual, initial, jac=jacobian, x_scale="jac",
                           ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=60)
    fitted = unpack(result.x)
    difference = (fitted.apply(loads) - waves)[..., *upper]
    report = _optimizer_diagnostics(result, difference)
    report.update(
        initial_weighted_rms_per_real_coordinate=_rms(first),
        min_chart_denominator_gap=min(_normalized_gap(fitted.q + y) for y in loads),
        gain_condition=float(np.linalg.cond(fitted.k)),
        max_fitted_wave_singular_value=max(float(np.linalg.norm(w, 2)) for w in fitted.apply(loads)),
    )
    return fitted, report


def fit_chart(loads, waves, ideal, covariance=None):
    """Fit a reciprocal raw-wave chart for five characterized shunt states.

    Loads and ideal standards have shape (5,n,n), ordered OFF, two scalar
    loads, separated diagonal load, connected bridge. The nominal design
    selects the bridge pattern; calibration uses the actual measured complex
    loads. The objective uses the upper triangles of measured waves without
    averaging duplicated entries. Reciprocity defects are reported separately.

    Covariance is either five real (2m,2m) blocks or one real (10m,10m)
    array, m=n(n+1)/2. Each state groups [Re upper, Im upper]. Omitting
    covariance gives equal weights. Covariance describes wave errors.

    The reciprocal initializer uses scalar projections of the first two
    relative loads. Above 8% relative non-scalar Frobenius deviation, or if
    that seed fails or gives a poor fit, use the general homogeneous SVD.
    The reciprocity-constrained GLS is a local optimization in either case.
    """
    loads, waves, ideal = (np.asarray(value, dtype=complex) for value in (loads, waves, ideal))
    if (waves.ndim != 3 or waves.shape[0] != 5 or waves.shape[1] != waves.shape[2]
            or waves.shape[1] == 0 or loads.shape != waves.shape or ideal.shape != waves.shape):
        raise ValueError("Expected five square, same-sized loads, waves and ideal standards.")
    if not all(np.isfinite(value).all() for value in (loads, waves, ideal)):
        raise ValueError("The five records and standards must be finite.")
    n = waves.shape[-1]
    upper = np.triu_indices(n)
    whiten = _whitener(covariance, 5, len(upper[0]))
    load_defect = _rms(loads - loads.swapaxes(-1, -2))
    wave_defect = _rms(waves - waves.swapaxes(-1, -2))
    loads = _sym(loads)
    scalar_sets = loads[1:3] - loads[0]
    projections = (np.trace(scalar_sets, axis1=1, axis2=2) / n)[:, None, None] * np.eye(n)
    deviations = [
        float(np.linalg.norm(value - projection) / max(np.linalg.norm(value), 1e-300))
        for value, projection in zip(scalar_sets, projections, strict=True)
    ]
    candidates = []
    failures = {}
    measured_scale = max(_rms(waves[..., *upper]), 1e-3)
    for name, initializer in (("symplectic", _structured_seed), ("homogeneous_svd", _general_seed)):
        if name == "symplectic" and max(deviations) > 0.08:
            failures[name] = "Scalar deviation exceeded 8% of relative load norm."
            continue
        try:
            if name == "symplectic":
                start, initializer_report = initializer(loads, _upper_symmetric(waves), ideal)
            else:
                start, initializer_report = initializer(loads, _upper_symmetric(waves))
            chart, fit_report = _fit_reciprocal(loads, waves, start, whiten, upper)
            candidates.append((name, chart, {**initializer_report, **fit_report}))
            acceptable = (fit_report["raw_wave_rms"] <= 0.003 * measured_scale
                          if covariance is None else fit_report["weighted_rms_per_real_coordinate"] <= 4)
            if fit_report["success"] and fit_report["locally_identifiable"] and acceptable:
                break
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failures[name] = str(exc)
    if not candidates:
        raise ValueError(f"Five-state chart calibration failed: {failures}")
    name, chart, report = min(candidates, key=lambda item: item[2]["weighted_rms_per_real_coordinate"])
    report.update(
        initializer=name,
        fallback=name != "symplectic",
        initializer_failures=failures,
        attempted_initializers=[entry[0] for entry in candidates],
        scalar_load_relative_deviation=deviations,
        load_reciprocity_rms=load_defect,
        measured_wave_reciprocity_rms=wave_defect,
        max_measured_wave_singular_value=max(float(np.linalg.norm(w, 2)) for w in waves),
        covariance_weighted=covariance is not None,
    )
    return chart, report


def _board_blocks(board_y, n):
    board_y = np.asarray(board_y, dtype=complex)
    if board_y.shape[-2:] != (2 * n, 2 * n) or not np.isfinite(board_y).all():
        raise ValueError("Board admittance must consist of finite (2n,2n) matrices.")
    if not np.allclose(board_y, board_y.swapaxes(-1, -2), atol=1e-11, rtol=1e-9):
        raise ValueError("Board admittance must be reciprocal in p[], q[] order.")
    board_y = _sym(board_y)
    return board_y[..., :n, :n], board_y[..., :n, n:], board_y[..., n:, n:]


def _embed(blocks, u, derivative=False):
    pp, pq, qq = blocks
    qp = pq.swapaxes(-1, -2)
    transfer = np.linalg.solve(qq + u, qp).swapaxes(-1, -2)
    value = _sym(pp - transfer @ qp)
    return (value, transfer) if derivative else value


def embedded(board_y, u):
    """Input admittance at p for a reciprocal q load, with broadcastable batches."""
    u = np.asarray(u, dtype=complex)
    if u.ndim < 2 or not u.shape[-1] or u.shape[-1] != u.shape[-2] or not np.isfinite(u).all():
        raise ValueError("DUT admittance must consist of finite square matrices.")
    return _embed(_board_blocks(board_y, u.shape[-1]), _sym(u))


def unembed(board_y, y):
    """Recover U at q from p admittance y, with broadcastable full-rank boards."""
    y = np.asarray(y, dtype=complex)
    if y.ndim < 2 or not y.shape[-1] or y.shape[-1] != y.shape[-2] or not np.isfinite(y).all():
        raise ValueError("Embedded admittance must consist of finite square matrices.")
    n = y.shape[-1]
    pp, pq, qq = _board_blocks(board_y, n)
    singular = np.linalg.svd(pq, compute_uv=False)
    if np.any(singular[..., -1] <= np.finfo(float).eps * n * np.maximum(1, singular[..., 0])):
        raise ValueError("Board p–q coupling cannot support unique unembedding.")
    return _sym(pq.swapaxes(-1, -2) @ np.linalg.solve(pp - _sym(y), pq) - qq)


def series_delta(board0, board1, u):
    """Input-admittance change caused by switching between characterized boards."""
    return embedded(board1, u) - embedded(board0, u)


def _series_seed(delta, nominal_s):
    """Principal and uniform negative roots for the ideal series transform."""
    r = np.sqrt(np.diag(nominal_s))
    h = -r[:, None] * delta * r[None, :]
    argument = h @ h + 4 * h
    principal = np.asarray(sqrtm(argument), dtype=complex)
    positive = _sym((h + principal) / (2 * r[:, None] * r[None, :]))
    negative = _sym((h - principal) / (2 * r[:, None] * r[None, :]))
    return positive, negative, {
        "principal_root_passivity_floor": _hermitian_floor(positive),
        "principal_root_identity_relative_residual": float(
            np.linalg.norm(principal @ principal - argument) / max(np.linalg.norm(argument), 1e-300)
        ),
        "principal_root_min_real_eigenvalue": float(np.min(np.linalg.eigvals(principal).real)),
    }


def recover_series(chart, wave, board0, board1, nominal_s, covariance=None, guess=None, *, extra=None):
    """Recover reciprocal U from W_j = chart(F_j(U) - F_0(U)).

    Board admittances include measured parasitics and use node order p[], q[].
    The positive diagonal nominal series difference supplies a seed for the
    ideal formula. Raw-wave GLS then uses the full, possibly noncommuting
    embeddings. An optional extra=(wave2, board2, covariance2) adds a second
    physical series state measured against the same OFF reference. Covariance
    is real (2m,2m) on [Re upper, Im upper] per series observation, conditional
    on the chart and board characterization. The two residual blocks are
    weighted independently. A covariance of None gives that block unit weights.
    Branch checks compare selected starts and local rank. Even scalar passive
    boards with a changing q shunt can have multiple passive roots.
    """
    nominal_s = np.asarray(nominal_s)
    n = len(chart.k)
    upper = np.triu_indices(n)
    basis = _matrix_basis(n, upper)
    observed = [wave]
    boards = [board0, board1]
    covariances = [covariance]
    if extra is not None:
        wave2, board2, covariance2 = extra
        observed.append(wave2)
        boards.append(board2)
        covariances.append(covariance2)
    waves = np.asarray(observed, dtype=complex)
    count = len(observed)
    if waves.shape != (count, n, n) or not np.isfinite(waves).all():
        raise ValueError("Series wave shape disagrees with the finite chart.")
    if (nominal_s.shape != (n, n) or not np.isfinite(nominal_s).all()
            or np.any(nominal_s.imag) or not np.allclose(nominal_s, np.diag(np.diag(nominal_s)),
                                                       rtol=0, atol=1e-12)
            or np.any(np.diag(nominal_s).real <= 0)):
        raise ValueError("Nominal series difference must be positive real diagonal.")
    if any(np.shape(board) != (2 * n, 2 * n) for board in boards):
        raise ValueError("Series recovery expects one characterization matrix per board.")
    blocks = _board_blocks(np.stack(boards), n)
    whiteners = [_whitener(cov, 1, len(basis)) for cov in covariances]
    rows_per_state = 2 * len(basis)

    def whiten(values):
        states = values.reshape(count, rows_per_state, *values.shape[1:])
        return np.concatenate([weight(state) for weight, state in zip(whiteners, states, strict=True)])

    failures = {}
    seeds = []
    if guess is not None:
        guess = np.asarray(guess, dtype=complex)
        if guess.shape != (n, n) or not np.isfinite(guess).all():
            raise ValueError("Series guess must be finite and have the target shape.")
        seeds.append(("supplied", _sym(guess)))
    root_report = {}
    try:
        delta = chart.inverse(waves[0])
        positive, negative, root_report = _series_seed(delta, nominal_s.real)
        try:
            seeds.append(("principal_unembedded", unembed(board0, positive)))
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures["principal_unembedded"] = str(exc)
        seeds.extend((("principal", positive), ("negative", negative)))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        failures["principal"] = str(exc)
    seeds.append(("matched", np.eye(n, dtype=complex)))

    def unpack(parameters):
        return np.einsum("m,mij->ij", _unpack(parameters), basis)

    def predicted(u):
        effective = _embed(blocks, u)
        return chart.apply(effective[1:] - effective[0])

    def residual(parameters):
        delta = (predicted(unpack(parameters)) - waves)[..., *upper]
        return whiten(_pack(delta))

    def tangent_terms(u):
        effective, transfer = _embed(blocks, u, derivative=True)
        denominator = chart.q + effective[1:] - effective[0]
        left = np.linalg.solve(
            denominator, np.broadcast_to(chart.k.T, denominator.shape)
        ).swapaxes(-1, -2)

        def congruence(q):
            q = q[:, None]
            return (q @ basis @ q.swapaxes(-1, -2))[..., *upper].swapaxes(-1, -2)

        return congruence(left @ transfer[0]), congruence(left @ transfer[1:])

    def jacobian(parameters):
        off_tangent, series_tangent = tangent_terms(unpack(parameters))
        return whiten(_real_jacobian(off_tangent - series_tangent))

    candidates = []
    for label, seed in seeds:
        if not np.isfinite(seed).all():
            failures[label] = "Nonfinite series seed."
            continue
        if any(np.linalg.norm(seed - old) < 1e-10 * max(1, np.linalg.norm(seed))
               for _, old, *_ in candidates):
            continue
        try:
            fit = least_squares(residual, _pack(seed[upper]), jac=jacobian, x_scale="jac",
                                ftol=1e-11, xtol=1e-11, gtol=1e-12, max_nfev=70)
            u = unpack(fit.x)
            floor = _hermitian_floor(u)
            candidates.append((label, seed, u, fit, floor))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failures[label] = str(exc)
    if not candidates:
        raise ValueError(f"Series recovery failed: {failures}")

    # Strict dissipation resolves the nominal sign when the actual measurement
    # supports it. Keep unsuccessful or nonpassive fits visible in the audit.
    residual_minimum = min(_rms(candidate[3].fun) for candidate in candidates)
    observed_scale = _rms(whiten(_pack(waves[..., *upper])))
    admissible_slack = 1e-10 * max(1, observed_scale)
    competitive = [candidate for candidate in candidates
                   if _rms(candidate[3].fun) <= residual_minimum + admissible_slack]
    passive = [candidate for candidate in competitive
               if candidate[4] > 1e-12 * max(1, np.linalg.norm(candidate[2], 2))]
    # Preserve starting-order priority within the explicitly comparable fits.
    label, _, u, result, floor = min(passive or competitive, key=lambda item: not item[3].success)
    effective = _embed(blocks, u)
    admittance_delta = effective[1:] - effective[0]
    passive_distances = [
        float(np.linalg.norm(other - u) / max(np.linalg.norm(u), 1e-300))
        for _, _, other, _, _ in passive
    ]
    report = _optimizer_diagnostics(result, (predicted(u) - waves)[..., *upper])
    off_tangent, series_tangent = tangent_terms(u)
    wave_tangent = _real_jacobian(off_tangent - series_tangent)
    raw_singular = np.linalg.svd(wave_tangent, compute_uv=False)
    term_scale = max(np.linalg.norm(off_tangent.reshape(-1, len(basis)), 2),
                     np.linalg.norm(series_tangent.reshape(-1, len(basis)), 2))
    resolution = np.finfo(float).eps * max(wave_tangent.shape) * term_scale
    raw_rank = int(np.count_nonzero(raw_singular > resolution))
    singular_by_state = np.linalg.svd(wave_tangent.reshape(count, rows_per_state, -1), compute_uv=False)
    scales_by_state = np.maximum(np.linalg.norm(off_tangent, 2, axis=(-2, -1)),
                                np.linalg.norm(series_tangent, 2, axis=(-2, -1)))
    ranks_by_state = np.count_nonzero(
        singular_by_state > np.finfo(float).eps * rows_per_state * scales_by_state[:, None], axis=1
    )
    inverse_gaps = [_normalized_gap(_upper_symmetric(record) - chart.a) for record in waves]
    forward_gaps = [_normalized_gap(chart.q + delta) for delta in admittance_delta]
    report.update(
        **root_report,
        initializer=label,
        initializer_failures=failures,
        passivity_floor=floor,
        strictly_passive=bool(passive),
        effective_state_passivity_floor=[_hermitian_floor(y) for y in effective],
        max_relative_passive_candidate_distance=max(passive_distances, default=None),
        distinct_competitive_passive_candidate=any(distance > 1e-5 for distance in passive_distances),
        candidate_audit=[{
            "initializer": name,
            "optimizer_success": bool(fit.success),
            "weighted_rms_per_real_coordinate": _rms(fit.fun),
            "weighted_rms_by_state": [_rms(row) for row in fit.fun.reshape(count, rows_per_state)],
            "weighted_squared_residual": float(np.dot(fit.fun, fit.fun)),
            "passivity_floor": candidate_floor,
        } for name, _, _, fit, candidate_floor in candidates],
        series_state_count=count,
        min_board_denominator_gap=min(_normalized_gap(qq + u) for qq in blocks[2]),
        chart_inverse_denominator_gap=min(inverse_gaps),
        chart_inverse_denominator_gap_by_state=inverse_gaps,
        chart_forward_denominator_gap=min(forward_gaps),
        chart_forward_denominator_gap_by_state=forward_gaps,
        series_admittance_change_rms=_rms(admittance_delta[..., *upper]),
        series_admittance_change_rms_by_state=[_rms(delta[upper]) for delta in admittance_delta],
        series_tangent_retention=float(raw_singular[0] / max(term_scale, 1e-300)),
        raw_wave_jacobian_sigma_min=float(raw_singular[-1]),
        raw_wave_jacobian_sigma_min_by_state=singular_by_state[:, -1].tolist(),
        raw_jacobian_rank=raw_rank,
        raw_jacobian_rank_by_state=ranks_by_state.tolist(),
        locally_identifiable=bool(report["locally_identifiable"] and raw_rank == wave_tangent.shape[1]),
        covariance_weighted=any(cov is not None for cov in covariances),
        covariance_weighted_by_state=[cov is not None for cov in covariances],
    )
    return u, report
