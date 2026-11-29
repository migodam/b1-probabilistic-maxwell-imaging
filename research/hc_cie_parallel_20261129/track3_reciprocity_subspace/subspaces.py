"""Orthogonal current spaces and rank diagnostics in reciprocal coordinates."""
from __future__ import annotations

from collections import Counter
from time import perf_counter, process_time

import numpy as np
from scipy import linalg as la
from scipy.fft import fftn, ifftn

from vendor.reciprocity import ReciprocityProjector, skew


def relative(delta, reference):
    return float(la.norm(delta) / max(la.norm(reference), 1e-300))


def remove_basis(matrix, basis):
    return matrix - basis @ (basis.conj().T @ matrix)


def disk_mask(shape, radius):
    iy, ix = [np.rint(np.fft.fftfreq(n) * n).astype(int) for n in shape]
    return iy[:, None] ** 2 + ix[None, :] ** 2 <= radius ** 2


def disk_columns(mask):
    # Each column is one orthonormal spatial Fourier mode, in C grid order.
    iy, ix = np.nonzero(mask)
    y, x = np.indices(mask.shape).reshape(2, -1)
    phase = np.outer(y, iy) / mask.shape[0] + np.outer(x, ix) / mask.shape[1]
    return np.exp(2j * np.pi * phase) / np.sqrt(mask.size)


class FourierSpan:
    """P_F + P_(orth((I-P_F)[V,U])) using an FFT and a thin basis."""

    def __init__(self, shape, radius, extra, tolerance):
        self.shape = shape
        self.mask = disk_mask(shape, radius)
        extra = extra - self.fourier(extra)
        extra -= self.fourier(extra)
        left, sigma, _ = la.svd(extra, full_matrices=False, check_finite=False)
        retained = left[:, sigma > tolerance]
        retained -= self.fourier(retained)
        orth, _ = la.qr(retained, mode="economic", check_finite=False)
        self.extra = np.ascontiguousarray(orth)
        self.extra_h = np.ascontiguousarray(self.extra.conj().T)
        self.rank = int(self.mask.sum() + self.extra.shape[1])

    def fourier(self, matrix):
        # Batch-first storage keeps the two spatial FFT axes contiguous.
        work = np.ascontiguousarray(matrix.T).reshape((-1,) + self.shape)
        spec = fftn(work, axes=(-2, -1), norm="ortho")
        spec[:, ~self.mask] = 0
        return ifftn(spec, axes=(-2, -1), norm="ortho").reshape(work.shape[0], -1).T

    def __call__(self, matrix):
        return self.fourier(matrix) + self.extra @ (self.extra_h @ matrix)


def grow_spans(shape, mf, ts, tolerance, previous):
    # Modes already resolved at a coarse stage are valid at the finer stage
    # analytically; carrying them prevents rank-cutoff drift near collinearity.
    old0, old1 = [q.extra if q is not None else ts.V[:, :0] for q in previous]
    base = FourierSpan(shape, mf, np.column_stack((ts.V, old0)), tolerance)
    augmented = FourierSpan(shape, mf, np.column_stack((base.extra, ts.U, old1)), tolerance)
    return base, augmented


class ThreeSpace:
    """Exact up to stated roundoff, relative to the union of used Rx rows."""

    def __init__(self, S, B):
        self.S, self.B = S, B
        _, self.receiver_sigma, vh = la.svd(S, full_matrices=False, check_finite=False)
        self.receiver_floor = np.finfo(float).eps * max(S.shape) * self.receiver_sigma[0]
        self.V = np.ascontiguousarray(vh[self.receiver_sigma > self.receiver_floor].conj().T)
        start_wall, start_cpu = perf_counter(), process_time()
        self.reciprocity = ReciprocityProjector(B)
        self.incident_svd_wall = perf_counter() - start_wall
        self.incident_svd_cpu = process_time() - start_cpu
        self.b_sigma = self.reciprocity.sigma
        self.incident_basis = self.reciprocity.W.conj()
        self.incident_floor = np.finfo(float).eps * max(B.shape) * self.b_sigma[0]
        self.dark_b = remove_basis(remove_basis(B.conj(), self.V), self.V)
        self.dark_sigma = la.svdvals(self.dark_b, check_finite=False)
        # Build the geometry from the unitary incident basis used by the
        # projector, so it also contains its weakest retained directions.
        dark_q = remove_basis(remove_basis(self.incident_basis, self.V), self.V)
        left, sig, _ = la.svd(dark_q, full_matrices=False, check_finite=False)
        self.U = np.ascontiguousarray(left[:, sig > np.finfo(float).eps * max(B.shape)])
        # Re-orthogonalize the retained tiny singular directions against V.
        if self.U.shape[1]:
            self.U, _ = la.qr(remove_basis(self.U, self.V), mode="economic", check_finite=False)
        self.augmented = np.column_stack((self.V, self.U))

    def pperp(self, matrix):
        return remove_basis(matrix, self.augmented)


class TimedReciprocity:
    """The 11-29 SVD solution of the skew Sylvester equation."""

    def __init__(self, three):
        self.projector = three.reciprocity
        self.setup_wall = three.incident_svd_wall
        self.setup_cpu = three.incident_svd_cpu
        self.calls = Counter()
        self.wall = Counter()
        self.cpu = Counter()

    def __call__(self, J, stage):
        wall, cpu = perf_counter(), process_time()
        out = self.projector(J)
        self.wall[stage] += perf_counter() - wall
        self.cpu[stage] += process_time() - cpu
        self.calls[stage] += 1
        return out

    def receipt(self):
        return {
            "setup_wall_s": self.setup_wall,
            "setup_cpu_s": self.setup_cpu,
            "calls_by_mf": dict(self.calls),
            "wall_s_by_mf": dict(self.wall),
            "cpu_s_by_mf": dict(self.cpu),
            "rank_B": self.projector.rank,
            "constraint_rank": self.projector.constraint_rank,
        }


def relative_defect(J, B):
    c = J.T @ B
    # This also defines the zero-current diagnostic, with defect = 0.
    return relative(skew(c), c)


def constraint_spectrum(sig, ns):
    padded = np.zeros(ns)
    padded[:len(sig)] = sig
    i, j = np.triu_indices(ns, 1)
    return np.sort(np.hypot(padded[i], padded[j]) / np.sqrt(2.0))[::-1]


def spectrum_record(spectrum, reference, floors, numerical_floor):
    nonzero = spectrum[spectrum > numerical_floor]
    return {
        "rank": int(nonzero.size),
        "max_over_B": float(spectrum[0] / reference) if spectrum.size else 0.0,
        "min_nonzero_over_B": float(nonzero[-1] / reference) if nonzero.size else 0.0,
        "effective_counts": {str(f): int(np.count_nonzero(spectrum > f * reference)) for f in floors},
        "all_over_B": (spectrum / reference).tolist(),
    }


def masked_constraint_spectrum(S, B, mask, incident_floor):
    """Actual masked Rx null inside a common augmented T that includes Bbar.

    For column a, P_{ker S_a} Bbar is in T because T contains all Rx row
    spaces and Bbar. A small SVD gives its factor in a local unitary basis.
    Building the reduced skew map directly avoids squaring tiny singular values.
    """
    ns = B.shape[1]
    i, j = np.triu_indices(ns, 1)
    blocks, ranks = [], []
    for a in range(ns):
        Sa = S[mask[:, a]]
        _, sigma, vh = la.svd(Sa, full_matrices=False, check_finite=False)
        keep = sigma > np.finfo(float).eps * max(Sa.shape) * sigma[0]
        ranks.append(int(keep.sum()))
        va = vh[keep].conj().T
        ba = remove_basis(remove_basis(B.conj(), va), va)
        _, sig, bh = la.svd(ba, full_matrices=False, check_finite=False)
        nonzero = sig > incident_floor
        # Coefficients of b^T Q_a are the conjugate transpose of Q_a^* bbar.
        factors = (sig[nonzero, None] * bh[nonzero]).conj().T / np.sqrt(2.0)
        block = np.zeros((len(i), int(nonzero.sum())), complex)
        block[i == a] = factors[j[i == a]]
        block[j == a] = -factors[i[j == a]]
        blocks.append(block)
    reduced = np.column_stack(blocks)
    spec = la.svdvals(reduced, check_finite=False)
    return np.pad(spec, (0, len(i) - len(spec))), ranks


def scale_audit(S, B, mask, shape, radii, tolerance, floors, measured):
    ts = ThreeSpace(S, B)
    ns = B.shape[1]
    reference = ts.b_sigma[0]
    r = ts.V.shape[1]
    u = ts.U.shape[1]
    make_record = lambda spec: spectrum_record(spec, reference, floors, ts.incident_floor)
    global_spec = make_record(constraint_spectrum(ts.b_sigma, ns))
    union_spec = make_record(constraint_spectrum(ts.dark_sigma, ns))
    masked_spec, masked_ranks = None, None
    if measured:
        ps, masked_ranks = masked_constraint_spectrum(S, B, mask, ts.incident_floor)
        masked_spec = make_record(ps)
    rec = ts.reciprocity
    rng = np.random.default_rng(1773)
    random = rng.normal(size=B.shape) + 1j * rng.normal(size=B.shape)
    jr = rec(random)
    rows = []
    previous = (None, None)
    for mf in radii:
        f = disk_columns(disk_mask(shape, mf))
        f0 = remove_basis(f, ts.V)
        f1 = ts.pperp(f)
        _, v, _ = la.svd(f1, full_matrices=False, check_finite=False)
        span0, span1 = grow_spans(shape, mf, ts, tolerance, previous)
        if mf != 4:  # Radius 4 is a spectral sensitivity, outside the actual schedule.
            previous = (span0, span1)
        g0, _, _ = la.svd(f0, full_matrices=False, check_finite=False)
        # Use the actual numerical B0 dimension in the Fourier-dark span.
        b0spec = la.svdvals(g0[:, :span0.rank - r].T @ B, check_finite=False)
        masked_dim = None if masked_ranks is None else span1.rank * ns - sum(masked_ranks)
        sf = {
            "mf": mf,
            "M": int(f.shape[1]),
            "V_rank": r,
            "U_rank": u,
            "rank_B0": span0.rank,
            "rank_B1": span1.rank,
            "rank_perp_F": int(np.count_nonzero(v > tolerance)),
            "naive_equation_fraction": (ns - 1) / (2.0 * f.shape[1]),
            "full_fraction": global_spec["rank"] / (span1.rank * ns),
            "union_dark_fraction": union_spec["rank"] / max(1, (span1.rank - r) * ns),
            "masked_dark_fraction": None if masked_dim is None else masked_spec["rank"] / max(1, masked_dim),
            "receiver_annihilation_perp_F": relative(S @ f1, S),
            "incident_annihilation_perp_F": relative(B.T @ f1, B),
            "span_Bbar_relative_error": relative(span1(B.conj()) - B.conj(), B),
            "span_incident_basis_relative_error": relative(
                span1(ts.incident_basis) - ts.incident_basis, ts.incident_basis),
            "span_B0_in_B1_relative_error": relative(span1(span0(random)) - span0(random), random),
            "commutator": relative(span1(jr) - rec(span1(random)), random),
            "projection_idempotence": relative(span1(span1(random)) - span1(random), random),
            "B0_dark_spectrum": make_record(constraint_spectrum(b0spec, ns)),
        }
        rows.append(sf)
    trunc_v = ts.V[:, :15]
    trunc_dark = remove_basis(B.conj(), trunc_v)
    return {
        "source_count": ns,
        "receiver_rows": S.shape[0],
        "receiver_rank_threshold": ts.receiver_floor,
        "receiver_singular_values": ts.receiver_sigma.tolist(),
        "incident_rank_threshold": ts.incident_floor,
        "incident_spectrum_over_B": (ts.b_sigma / reference).tolist(),
        "dark_incident_spectrum_over_B": (ts.dark_sigma / reference).tolist(),
        "numerical_kernel_residual": relative(S - (S @ ts.V) @ ts.V.conj().T, S),
        "trunc15_receiver_tail_relative": relative(S - (S @ trunc_v) @ trunc_v.conj().T, S),
        "trunc15_dark_spectrum": make_record(constraint_spectrum(la.svdvals(trunc_dark), ns)),
        "reciprocal_defect_after_projection": relative_defect(jr, B),
        "reciprocal_projection_idempotence": relative(rec(jr) - jr, jr),
        "global_spectrum": global_spec,
        "union_dark_spectrum": union_spec,
        "sourcewise_dark_spectrum": masked_spec,
        "sourcewise_receiver_ranks": masked_ranks,
        "rows": rows,
    }
