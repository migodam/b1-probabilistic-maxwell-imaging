"""Source-grouped weak-receive and strong-propagation routing."""

from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy import fft, linalg
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from samplers import source_groups


@dataclass
class ReceiveGroup:
    rows: np.ndarray
    cols: np.ndarray
    visible: np.ndarray
    sigma: np.ndarray

    def weak(self, values):
        return values - self.visible @ (self.visible.conj().T @ values)


def receiver_space(observation, cutoff, timer):
    """Return grouped complementary projectors and a training-only TSVD current."""
    groups = []
    anchor = np.zeros_like(observation.E)
    for rows, cols in source_groups(observation.mask):
        timer.check()
        S = observation.S[rows]
        u, sigma, vh = linalg.svd(S, full_matrices=False, check_finite=False)
        keep = sigma > 0
        if len(sigma):
            keep &= sigma >= cutoff * sigma[0]
        visible = vh[keep].conj().T.copy()
        y = observation.Y[np.ix_(rows, cols)]
        singular_values = sigma[keep]
        anchor[:, cols] = visible @ ((u[:, keep].conj().T @ y) / singular_values[:, None])
        groups.append(ReceiveGroup(rows, cols, visible, singular_values))
        timer.counts["receiver_svd"] += 1
        timer.log(event="receiver_spectrum", sources=cols.tolist(), receivers=rows.tolist(),
                  rank=visible.shape[1], relative_spectrum=(sigma / sigma[0]).tolist()
                  if len(sigma) and sigma[0] > 0 else [])
    return anchor, groups


def project_weak(values, groups):
    result = np.empty_like(values)
    for group in groups:
        result[:, group.cols] = group.weak(values[:, group.cols])
    return result


def fourier_mask(shape, radius):
    y = fft.fftfreq(shape[0]) * shape[0]
    x = fft.fftfreq(shape[1]) * shape[1]
    return y[:, None] ** 2 + x[None, :] ** 2 <= radius ** 2 + 1e-8


def to_fourier(values, shape, mask):
    return fft.fft2(values.reshape((*shape, values.shape[1])), axes=(0, 1),
                    norm="ortho", workers=1)[mask]


def from_fourier(values, shape, mask):
    spectra = np.zeros((*shape, values.shape[1]), dtype=complex)
    spectra[mask] = values
    return fft.ifft2(spectra, axes=(0, 1), norm="ortho", workers=1).reshape(-1, values.shape[1])


@dataclass
class RouteBlock:
    group: ReceiveGroup
    basis: np.ndarray
    propagated: np.ndarray
    factor: tuple


def propagation_modes(group, physical, settings, timer):
    """Lanczos/Arnoldi on P_N G* G P_N, with no dense volume Green matrix."""
    start, cpu = perf_counter(), process_time()
    n = physical.observation.E.shape[0]
    k = min(settings.route_rank, n - group.visible.shape[1], n - 2)
    if k < 1:
        return np.empty((n, 0), dtype=complex)

    def gram(vector):
        timer.check()
        weak = group.weak(vector)
        timer.counts["route_gram_calls"] += 1
        return group.weak(physical.green_adjoint(physical.green(weak)))

    operator = LinearOperator((n, n), matvec=lambda x: gram(x[:, None])[:, 0], dtype=complex)
    rng = np.random.default_rng(137)
    v0 = group.weak((rng.normal(size=n) + 1j * rng.normal(size=n))[:, None])[:, 0]
    try:
        values, vectors = eigsh(operator, k=k, v0=v0, which="LA", tol=settings.route_eig_tolerance,
                                maxiter=settings.route_eig_iterations, ncv=min(n, max(2 * k + 1, 20)))
        solver = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        solver = "partial"
    if len(values):
        order = np.argsort(values)[::-1]
        values = values[order]
        values, vectors = values[values > 0], vectors[:, order[values > 0]]
        certified = vectors.shape[1] > 0
        if certified:
            residuals = np.linalg.norm(gram(vectors) - vectors * values, axis=0)
            relative = residuals / np.maximum(values, np.finfo(float).tiny)
            qualified = (values >= settings.route_eigen_fraction * values[0]) & (
                relative <= 10 * settings.route_eig_tolerance
            )
            vectors, values = vectors[:, qualified], values[qualified]
        else:
            relative = np.empty(0)
    else:
        vectors, relative = np.empty((n, 0), dtype=complex), np.empty(0)
    basis = linalg.orth(group.weak(vectors), rcond=1e-8) if vectors.shape[1] else vectors
    rank = basis.shape[1]
    timer.log(event="route_spectrum", sources=group.cols.tolist(), received_rows=len(group.rows),
              solver=solver, visible_rank=group.visible.shape[1], route_rank=rank,
              eigenvalues=values.tolist(), relative_eigen_residuals=relative.tolist(),
              weak_error=float(np.linalg.norm(group.visible.conj().T @ basis)),
              orthogonality_error=float(np.linalg.norm(basis.conj().T @ basis - np.eye(rank))),
              receiver_leakage_norm=float(np.linalg.norm(physical.observation.S[group.rows] @ basis)),
              build_wall_s=perf_counter() - start, build_cpu_s=process_time() - cpu)
    return basis


def graph_blocks(groups, modes, frequency_mask, physical, settings, timer):
    """Prepare small graph projections inside each active Soft-Visible space."""
    blocks = []
    shape = physical.observation.shape
    for group, basis in zip(groups, modes, strict=True):
        timer.check()
        if not basis.shape[1]:
            continue
        # P_N F F* P_N is a contraction. Orthonormalize the resulting span so
        # the actual restricted graph update is an orthogonal projection.
        embedded = from_fourier(to_fourier(basis, shape, frequency_mask), shape, frequency_mask)
        q = linalg.orth(group.weak(embedded), rcond=1e-6)
        if not q.shape[1]:
            continue
        propagated = settings.ap_scale * physical.green(q)
        source_propagated = physical.green(basis)
        original_top = np.linalg.norm(source_propagated, ord=2) ** 2
        effective_ritz = linalg.eigvalsh(propagated.conj().T @ propagated).real / settings.ap_scale ** 2
        timer.log(event="route_dictionary_ritz", sources=group.cols.tolist(),
                  original_route_top=float(original_top),
                  effective_ritz=effective_ritz[::-1].tolist(),
                  effective_ritz_vs_original_top=(effective_ritz[::-1] / max(original_top, np.finfo(float).tiny)).tolist(),
                  modal_overlap=float(np.linalg.norm(basis.conj().T @ q) ** 2 / q.shape[1]))
        normal = np.eye(q.shape[1]) + propagated.conj().T @ propagated
        factor = linalg.cho_factor(normal, check_finite=False)
        blocks.append(RouteBlock(group, q, propagated, factor))
        timer.counts["route_small_cholesky"] += 1
    return blocks


def ap_step(current, total, contrast, blocks, scale):
    """Project to the fixed-material state and back to the routed graph.

    Joint Euclidean coordinates are (current / scale, total field). The two
    orthogonal projectors here are nonexpansive for a frozen material and graph
    anchor. The outer material readout and moving anchor have no such guarantee.
    """
    x = current / scale
    q = contrast[:, None] / scale
    state_field = (q.conj() * x + total) / (1 + abs(q) ** 2)
    defect_x = q * state_field - x
    defect_field = state_field - total
    delta_current, delta_field = np.zeros_like(current), np.zeros_like(total)
    for block in blocks:
        cols = block.group.cols
        rhs = block.basis.conj().T @ defect_x[:, cols] + block.propagated.conj().T @ defect_field[:, cols]
        coeff = linalg.cho_solve(block.factor, rhs, check_finite=False)
        delta_current[:, cols] = scale * (block.basis @ coeff)
        delta_field[:, cols] = block.propagated @ coeff
    route_norm = np.hypot(np.linalg.norm(delta_current) / scale, np.linalg.norm(delta_field))
    state_norm = np.hypot(np.linalg.norm(defect_x), np.linalg.norm(defect_field))
    fraction = float(route_norm / state_norm) if state_norm > 0 else 0.0
    return delta_current, delta_field, fraction
