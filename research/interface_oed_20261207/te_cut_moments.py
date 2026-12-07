"""Replay an exposed sharp TE phantom, using exact cut-cell polynomial moments."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / name) for name in
                ("base_polarization_20261202", "subcell_interface_inversion_20261202")]
from acquire import obs_id
from forward import WaveSolver, _basis
from materials import POLYGON, STRIPS, contrast

OBS_ID = obs_id("corner_gap", "TE")
DEFAULT_OUTPUT = ROOT / ".artifacts" / "interface_oed_20261207" / "te_cut_moments"
DEFAULT_ARCHIVE = ROOT / ".artifacts" / "base_polarization_20261202" / "run" / "offline" / (OBS_ID + ".npz")
POLYGONS = (POLYGON, *STRIPS)
CONTRASTS = np.array([4.8, 5.8, 5.8])


def clip_halfplane(poly, axis, plane, sign):
    if len(poly) == 0:
        return poly
    result = []
    first = poly[-1]
    first_gap = sign * (first[axis] - plane)
    for second in poly:
        second_gap = sign * (second[axis] - plane)
        if (first_gap >= 0) != (second_gap >= 0):
            cut = first + (second - first) * (first_gap / (first_gap - second_gap))
            cut[axis] = plane
            result.append(cut)
        if second_gap >= 0:
            result.append(second)
        first, first_gap = second, second_gap
    return np.asarray(result).reshape(-1, 2)


def clip_square(poly, lo, hi):
    for axis in range(2):
        poly = clip_halfplane(poly, axis, lo[axis], 1)
        poly = clip_halfplane(poly, axis, hi[axis], -1)
    return poly


def clip_segment(first, second, lo, hi):
    delta = second - first
    a, b = 0., 1.
    for axis in range(2):
        if delta[axis] == 0:
            if not lo[axis] <= first[axis] <= hi[axis]:
                return None
            continue
        p, q = np.sort(np.array([lo[axis] - first[axis], hi[axis] - first[axis]]) / delta[axis])
        a, b = max(a, p), min(b, q)
    if b <= a:
        return None
    return first + a * delta, first + b * delta


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class PhaseIntegrals:
    """Integrals in the unchanged Qp state space; shape derivatives hold the mesh fixed."""

    def __init__(self, wave):
        self.wave = wave
        self.n = wave.n
        self.h = wave.h
        self.order = wave.order
        self.local_dof = (wave.order + 1) ** 2
        unit, weight = leggauss(2 * wave.order + 1)
        self.q = (unit + 1) / 2
        self.w = weight / 2
        u, v = np.meshgrid(self.q, self.q)
        self.ref_tri = np.column_stack((u.ravel(), ((1 - u) * v).ravel()))
        self.tri_weight = (np.outer(self.w, self.w) * (1 - u)).ravel()

    def shape_gram(self, xy, weights):
        vx, dx = _basis(self.order, xy[:, 0])
        vy, dy = _basis(self.order, xy[:, 1])
        gx = (vy[:, :, None] * dx[:, None, :]).reshape(len(xy), self.local_dof)
        gy = (dy[:, :, None] * vx[:, None, :]).reshape(len(xy), self.local_dof)
        return gx.T @ (weights[:, None] * gx) + gy.T @ (weights[:, None] * gy)

    def triangle_gram(self, poly):
        gram = np.zeros((self.local_dof, self.local_dof))
        area = 0.
        for a, b in zip(poly[1:-1], poly[2:], strict=True):
            sides = np.array([a - poly[0], b - poly[0]])
            jac = abs(cross(*sides))
            if jac <= 1e-15:
                continue
            weights = self.tri_weight * jac
            gram += self.shape_gram(poly[0] + self.ref_tri @ sides, weights)
            area += jac / 2
        return gram, area

    def integrate(self, shift, direction=None):
        cells = self.n ** 2
        phases = len(POLYGONS)
        grams = np.zeros((phases, cells, self.local_dof, self.local_dof))
        shape_grams = np.zeros_like(grams) if direction is not None else None
        fractions = np.zeros((phases, cells))
        # TE H_z stiffness uses the rotated inverse electric permittivity.
        tangent_dyads = np.zeros((cells, 2, 2))
        boundary_length = np.zeros(cells)
        for p, polygon in enumerate(POLYGONS):
            normalized = (polygon + shift + self.wave.side / 2) / self.h
            begin = np.floor(normalized.min(axis=0)).astype(int).clip(0, self.n - 1)
            end = np.floor(normalized.max(axis=0)).astype(int).clip(0, self.n - 1) + 1
            next_vertex = np.roll(normalized, -1, axis=0)
            sign = np.sign(cross(normalized, next_vertex).sum())
            for row in range(begin[1], end[1]):
                for col in range(begin[0], end[0]):
                    cell = row * self.n + col
                    lo = np.array([col, row])
                    hi = lo + 1
                    clipped = clip_square(normalized, lo, hi)
                    if len(clipped) < 3:
                        continue
                    grams[p, cell], fractions[p, cell] = self.triangle_gram(clipped - lo)
                    for first, second in zip(normalized, next_vertex, strict=True):
                        interval = clip_segment(first, second, lo, hi)
                        if interval is None:
                            continue
                        a, b = interval
                        side = second - first
                        tang = side / np.linalg.norm(side)
                        length = np.linalg.norm(b - a)
                        tangent_dyads[cell] += length * np.outer(tang, tang)
                        boundary_length[cell] += length
                        if direction is not None:
                            normal = sign * np.array([tang[1], -tang[0]])
                            velocity = np.dot(normal, direction) / self.h
                            xy = (a - lo) + self.q[:, None] * (b - a)
                            shape_grams[p, cell] += self.shape_gram(xy, self.w * length * velocity)
        return grams, fractions, tangent_dyads, boundary_length, shape_grams

    def exact(self, parameters, direction=None):
        delta = parameters[2:]
        grams, frac, tang, length, shape_grams = self.integrate(parameters[:2], None if direction is None else direction[:2])
        weights = 1 / (1 + delta) - 1
        local = -np.einsum("p,peij->eij", weights, grams)
        variation = None
        if direction is not None:
            weight_derivative = -direction[2:] / (1 + delta) ** 2
            variation = -np.einsum("p,peij->eij", weight_derivative, grams)
            variation -= np.einsum("p,peij->eij", weights, shape_grams)
        return local, variation, frac, tang, length


def solve_local(wave, local, direction=None, adjoint=False):
    start = perf_counter()
    perturbation = scatter_local(wave, local)
    matrix = wave.vacuum + perturbation[wave.active][:, wave.active].tocsc()
    rhs = -(perturbation @ wave.incident)[wave.active]
    lu = splu(matrix)
    u = lu.solve(np.asfortranarray(rhs))
    prediction = wave.receiver @ u
    residual = max(np.linalg.norm(matrix @ u - rhs, axis=0) / np.linalg.norm(rhs, axis=0))
    tangent = check = pairing = None
    if direction is not None:
        state = wave.incident.copy()
        state[wave.active] += u
        d_rhs = -(scatter_local(wave, direction) @ state)[wave.active]
        d_state = lu.solve(np.asfortranarray(d_rhs))
        tangent = wave.receiver @ d_state
        if adjoint:
            rng = np.random.default_rng(719346)
            weight = rng.normal(size=prediction.shape) + 1j * rng.normal(size=prediction.shape)
            adj = lu.solve(np.asfortranarray(wave.receiver.conj().T @ weight), trans="H")
            check = abs(np.vdot(weight, tangent) - np.vdot(adj, d_rhs)) / max(1, abs(np.vdot(weight, tangent)))
            dual = lu.solve(np.asfortranarray(wave.receiver.T), trans="T")
            pairing = np.linalg.norm(tangent - dual.T @ d_rhs) / np.linalg.norm(tangent)
    return prediction, tangent, dict(wall_s=perf_counter() - start, residual=float(residual),
                                     unknowns=len(wave.active), lu_nonzero=lu.nnz,
                                     complex_adjoint_pairing_relative=check,
                                     transpose_tangent_pairing_relative=pairing)


def scatter_local(wave, local):
    return coo_matrix((local.ravel(), (wave.rows, wave.cols)), shape=wave.shape).tocsr()


def rms(x):
    return float(np.linalg.norm(x) / np.sqrt(x.size))


def score(prediction, archive, partitions):
    sigma = rms(archive["noise"])
    report = {}
    ref = archive["clean"]
    for label, inds in partitions.items():
        res = prediction[inds] - ref[inds]
        report[label] = dict(clean_relative=float(np.linalg.norm(res) / np.linalg.norm(ref[inds])),
                             rms=rms(res), bias_over_fitted_sigma=rms(res) / sigma)
    return report


def run(archive, output, orders):
    archive = dict(np.load(archive, allow_pickle=False))
    partitions = {
        "fit": np.ix_(archive["rx_train"], archive["tx_train"]),
        "hold_port": np.ix_(archive["rx_out"], archive["tx_out"]),
        "all": np.s_[:, :],
    }
    basis_sigma = rms(archive["noise"])
    result = {"observation_id": OBS_ID,
              "reference": "Independent 109 ppw TE conservative finite volumes; sharp polygons, known only offline",
              "sigma_fit_rms": basis_sigma, "sigma_hold_available": False,
              "sigma_convention": "Archived fit fixed-norm complex RMS. No target noise was added to the held channels.",
              "reference_73_vs_109": score(archive["clean_check"], archive, partitions),
              "modes": [], "derivatives": []}
    output.mkdir(exist_ok=True, parents=True)
    npz = {"truth_109": archive["clean"], "truth_73": archive["clean_check"], "fit_noise": archive["noise"]}
    for order in orders:
        wave = WaveSolver("TE", archive["theta"], archive["rx_xy"], archive["rx_pol"],
                          n=32, order=order, exterior_h=.0625)
        cuts = PhaseIntegrals(wave)
        parameters = np.r_[0., 0., CONTRASTS]
        direction = np.array([+.06, -.08, .19, -.27, .21])
        start = perf_counter()
        exact, differential, fractions, tang, length = cuts.exact(parameters, direction)
        prepare_s = perf_counter() - start
        phase_averaged = fractions.T @ CONTRASTS
        arithmetic_inverse = 1 / (1 + phase_averaged)
        series_inverse = 1 + fractions.T @ (1 / (1 + CONTRASTS) - 1)
        average = np.stack((arithmetic_inverse, arithmetic_inverse, np.zeros_like(arithmetic_inverse)), axis=-1)
        projection = np.divide(tang, length[:, None, None], out=np.zeros_like(tang), where=length[:, None, None] > 0)
        contrast_tensor = (series_inverse - arithmetic_inverse)[:, None] * projection[:, (0, 1, 0), (0, 1, 1)]
        n = wave.n
        pos = (np.arange(n) + .5) / n * 2. - 1.
        center = contrast("corner_gap", pos[None, :], pos[:, None]).ravel()
        center_inv = 1 / (1 + center)
        pixel = np.stack((center_inv, center_inv, np.zeros_like(center_inv)), axis=-1)
        for mode, coefficient in (("center_sample", pixel), ("exact_f_isotropic", average),
                                  ("exact_f_local_tensor", average + contrast_tensor)):
            fitted = wave.solve(coefficient.reshape(n, n, -1))
            stats = {key: value for key, value in fitted.stats.items() if key != "order"}
            result["modes"].append(dict(order=order, mode=mode, setup_wall_s=wave.setup_stats["wall_s"],
                                        geometric_integral_s=prepare_s, **score(fitted.y, archive, partitions), **stats))
            npz[f"q{order}_{mode}"] = fitted.y
        prediction, tangent, stats = solve_local(wave, exact, differential, adjoint=True)
        result["modes"].append(dict(order=order, mode="exact_phase_stiffness_moments", setup_wall_s=wave.setup_stats["wall_s"],
                                    geometric_integral_s=prepare_s, **score(prediction, archive, partitions), **stats))
        npz[f"q{order}_exact_phase_stiffness_moments"] = prediction
        npz[f"q{order}_tangent"] = tangent
        steps = []
        for step in (2e-4, 7e-5, 2e-5, 7e-6, 2e-6):
            left = solve_local(wave, cuts.exact(parameters - step * direction)[0])[0]
            right = solve_local(wave, cuts.exact(parameters + step * direction)[0])[0]
            central = (right - left) / (2 * step)
            port_error = np.linalg.norm(central - tangent) / np.linalg.norm(tangent)
            steps.append(dict(step=step, port_relative=float(port_error)))
            npz[f"q{order}_fd_{step:g}"] = central
        result["derivatives"].append(dict(order=order, direction=direction.tolist(), steps=steps,
                                           complex_adjoint_pairing_relative=stats["complex_adjoint_pairing_relative"],
                                           transpose_tangent_pairing_relative=stats["transpose_tangent_pairing_relative"]))
        print(json.dumps({"order": order, "hold": [(row["mode"], row["hold_port"]) for row in result["modes"] if row["order"] == order],
                          "derivatives": steps}, ensure_ascii=False), flush=True)
    np.savez_compressed(output / "arrays.npz", **npz)
    (output / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--order", type=int, nargs="+", default=[2])
    args = parser.parse_args()
    run(args.archive, args.output, args.order)


if __name__ == "__main__":
    main()
