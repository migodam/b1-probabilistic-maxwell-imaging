"""Double precision, masked EM IR-WRI for scattered fields on a nine-point grid."""

from itertools import count
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu


LAMBDA_SCALE = 1.0
TV_FRACTION = 0.004
MATERIAL_STEPS = 48
MAX_OUTER = 32


def differences(material, shape):
    image = material.reshape(shape)
    horizontal = np.zeros(shape)
    vertical = np.zeros(shape)
    horizontal[:, :-1] = np.diff(image, axis=1)
    vertical[:-1, :] = np.diff(image, axis=0)
    return horizontal, vertical


def differences_adjoint(horizontal, vertical):
    result = np.zeros_like(horizontal)
    result[:, :-1] -= horizontal[:, :-1]
    result[:, 1:] += horizontal[:, :-1]
    result[:-1, :] -= vertical[:-1, :]
    result[1:, :] += vertical[:-1, :]
    return result.ravel()


class MaterialTerm:
    """Fixed band and wavefield; drop residual rows independent of material."""

    def __init__(self, model):
        points = np.flatnonzero(np.asarray(model.sample.getnnz(axis=1)))
        mass_columns = model.mass[:, points].tocsr()
        rows = np.flatnonzero(np.asarray(mass_columns.getnnz(axis=1)))
        self.points, self.rows = points, rows
        self.mass = mass_columns[rows]
        self.mass_star = self.mass.conj().T
        self.mass_abs = abs(self.mass)
        self.sample = model.sample[points].tocsr()
        self.sample_star = self.sample.T
        self.sample_one = self.sample @ np.ones(self.sample.shape[1])
        self.z = model.z

    def bind(self, total, target, weight):
        self.field = self.z * total[self.points]
        self.target = target[self.rows]
        self.weight = weight
        field_abs = abs(self.field)
        probe = self.mass_abs @ (field_abs * self.sample_one[:, None])
        bound = np.sum(field_abs * (self.mass_abs.T @ probe), axis=1)
        return weight * (self.sample_star @ bound)

    def gradient(self, material):
        local = (self.sample @ material)[:, None] * self.field
        mismatch = (self.mass @ local) - self.target
        adjoint = self.mass_star @ mismatch
        gradient = np.sum((self.field.conj() * adjoint).real, axis=1)
        return self.weight * (self.sample_star @ gradient)


def material_step(material, upper, shape, terms, bound, alpha, timer, steps=MATERIAL_STEPS):
    """Projected primal-dual splitting for the convex material problem."""
    lipschitz = max(float(bound.max()), 1e-30)
    primal_step = 1.0 / lipschitz
    dual_step = lipschitz / 24.0
    horizontal = np.zeros(shape)
    vertical = np.zeros(shape)
    change = np.inf
    dual_change = 0.0
    for step in range(1, steps + 1):
        timer.check()
        gradient = sum(term.gradient(material) for term in terms)
        candidate = np.clip(material - primal_step * (
            gradient + differences_adjoint(horizontal, vertical)), 0., upper)
        change = float(np.max(abs(candidate - material)))
        if alpha:
            dx, dy = differences(2.0 * candidate - material, shape)
            new_horizontal = horizontal + dual_step * dx
            new_vertical = vertical + dual_step * dy
            scale = np.maximum(1.0, np.hypot(new_horizontal, new_vertical) / alpha)
            new_horizontal /= scale
            new_vertical /= scale
            dual_change = float(max(np.max(abs(new_horizontal - horizontal)),
                                    np.max(abs(new_vertical - vertical))) / alpha)
            horizontal, vertical = new_horizontal, new_vertical
        material = candidate
        if change <= 1e-11 and dual_change <= 1e-9:
            break
    return material, dict(material_inner_steps=step, material_primal_step_inf=change,
                          material_dual_step_relative=dual_change, material_lipschitz_bound=lipschitz)


class Wavefield:
    def __init__(self, model, data, mask):
        self.model = model
        self.data = data
        self.mask = mask
        self.scale = max(float(np.vdot(data[mask], data[mask]).real), 1e-30)
        self.lambda_value = None
        self.p_star = model.P.conj().T.tocsc()
        self.active_rx = np.flatnonzero(mask.any(axis=1))
        self.groups = {}
        for s, pattern in enumerate(mask[self.active_rx].T):
            self.groups.setdefault(tuple(np.flatnonzero(pattern)), []).append(s)

    def update(self, material, dual, timer):
        model = self.model
        timer.check()
        started = perf_counter()
        matrix = model.system(material).tocsc()
        contrast = model.grid_material(material)
        source = model.mass @ (contrast[:, None] * model.incident)
        assembled = perf_counter()
        factor = splu(matrix, permc_spec="COLAMD")
        factored = perf_counter()
        timer.check()
        base = factor.solve(source + dual)
        projected = self.p_star[:, self.active_rx].toarray(order="F")
        z = factor.solve(projected, trans="H")
        projected_at = perf_counter()
        del projected
        gram = z.conj().T @ z
        if self.lambda_value is None:
            self.lambda_value = LAMBDA_SCALE / max(float(gram.diagonal().real.mean()), 1e-30)
        strength = self.lambda_value
        correction_source = np.zeros_like(base)
        data_residual = self.data - model.P @ base
        for group, sources in self.groups.items():
            timer.check()
            if group:
                rows = np.asarray(group)
                sensor = gram[np.ix_(rows, rows)].copy()
                sensor[np.diag_indices_from(sensor)] += (1.0 / strength)
                rhs = data_residual[np.ix_(self.active_rx[rows], sources)]
                sensor_factor = cho_factor(sensor, check_finite=False)
                correction_source[:, sources] = z[:, rows] @ cho_solve(
                    sensor_factor, rhs, check_finite=False)
        reduced_at = perf_counter()
        field = base + factor.solve(correction_source)
        defect = matrix @ field - source - dual
        masked_residual = np.where(self.mask, model.P @ field - self.data, 0.0)
        port_normal = strength * (self.p_star @ masked_residual)
        residual = matrix.conj().T @ defect + port_normal
        normal_scale = (np.linalg.norm(matrix.conj().T @ (source + dual))
                        + strength * np.linalg.norm(self.p_star @ np.where(self.mask, self.data, 0.0)))
        details = dict(
            pde_grid_nodes=matrix.shape[0], pde_nnz=matrix.nnz,
            pde_lu_factor_nnz=factor.nnz, receiver_rank_columns=len(self.active_rx),
            pde_assembly_wall_s=assembled - started, pde_lu_factor_wall_s=factored - assembled,
            pde_projection_wall_s=projected_at - factored, receiver_schur_wall_s=reduced_at - projected_at,
            pde_wave_step_wall_s=perf_counter() - started,
            wave_normal_relative=float(np.linalg.norm(residual) / max(normal_scale, 1e-30)),
            relaxed_port_relative=float(np.linalg.norm(masked_residual) / np.sqrt(self.scale)),
            wave_lambda=strength,
        )
        timer.check()
        return field, details


def irwri(ports, timer, monitor, *, initial=None, source_calibration=None, outer_cap=MAX_OUTER):
    from pde_open import OpenHelmholtz

    upper, shape = ports[0].upper, ports[0].shape
    material = np.zeros_like(upper) if initial is None else np.clip(initial, 0., upper)
    models, waves, terms, duals = [], [], [], []
    for index, port in enumerate(ports):
        timer.check()
        start = perf_counter()
        options = {"source_calibration": source_calibration} if source_calibration else {}
        model = OpenHelmholtz(port.arrays, mode="huygens", refinement=1, **options)
        models.append(model)
        waves.append(Wavefield(model, port.Y, port.mask))
        terms.append(MaterialTerm(model))
        duals.append(np.zeros_like(model.incident))
        timer.log(event="pde_setup", band=index, elapsed_wall_s=perf_counter() - start,
                  source_calibration=getattr(model, "calibration", None))
    alpha = None
    outer_steps = count(1) if outer_cap is None else range(1, outer_cap + 1)
    for step in outer_steps:
        fields, diagnostics, targets, weights = [], [], [], []
        for index, (wave, dual) in enumerate(zip(waves, duals, strict=True)):
            timer.log(event="pde_wave_begin", band=index, step=step)
            field, info = wave.update(material, dual, timer)
            timer.counts["pde_wave_steps"] += 1
            timer.counts["pde_sparse_factors"] += 1
            timer.counts["pde_adjoint_receiver_rhs"] += info["receiver_rank_columns"]
            timer.log(event="pde_wave", band=index, step=step, **info)
            fields.append(field)
            diagnostics.append(info)
            targets.append(wave.model.A0 @ field - dual)
            weights.append(1.0 / (len(waves) * wave.scale * wave.lambda_value))
            if info["wave_normal_relative"] > 1e-7:
                raise ArithmeticError("IR-WRI HPD optimality residual exceeded 1e-7")
        start = perf_counter()
        bound = sum(term.bind(field + model.incident, target, weight)
                    for term, field, model, target, weight
                    in zip(terms, fields, models, targets, weights, strict=True))
        if alpha is None:
            air_bound = sum(term.bind(model.incident, target, weight)
                            for term, model, target, weight in zip(terms, models, targets, weights, strict=True))
            alpha = TV_FRACTION * float(np.median(air_bound[upper > 0])) * float(upper.max())
            for term, field, model, target, weight in zip(terms, fields, models, targets, weights, strict=True):
                term.bind(field + model.incident, target, weight)
        previous = material
        material, material_info = material_step(material, upper, shape, terms, bound, alpha, timer)
        monitor.last_raw = material.copy()
        timer.counts["inverse_updates"] += 1
        timer.counts["pde_material_inner_steps"] += material_info["material_inner_steps"]
        timer.log(event="pde_material", step=step, tv_weight=alpha,
                  material_delta_relative=float(np.linalg.norm(material - previous)
                                                / max(np.linalg.norm(material), 1e-30)),
                  elapsed_wall_s=perf_counter() - start, **material_info)
        for index, (model, field, dual) in enumerate(zip(models, fields, duals, strict=True)):
            source = model.mass @ (model.grid_material(material)[:, None] * (field + model.incident))
            defect = model.A0 @ field - source
            dual -= defect
            timer.log(event="pde_dual", step=step, band=index,
                      pde_relative_defect=float(np.linalg.norm(defect) / max(np.linalg.norm(source), 1e-30)),
                      pde_source_defect_norm=float(np.linalg.norm(defect)),
                      multiplier_norm=float(np.linalg.norm(dual)))
        monitor.audit(material, step, "irwri_tv_original_vie")
    return "IR_WRI_TV_step_cap"
