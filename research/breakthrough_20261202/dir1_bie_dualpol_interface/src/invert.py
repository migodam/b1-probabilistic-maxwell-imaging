"""Blind two-dimensional TM and TM+TE boundary inversion from noisy TRAIN only."""

import argparse
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import bie
from observation import Observation
from invert_fields import birth_maps, derivative_epsilon, free_fields, grid
from shape_geometry import (carve_split, circle, clearance, contour_initialization, delete_region,
                            flatten, inspect, material_ids, merge_regions, normals, open_void,
                            reshape, sampled, seal_mouth, topology)


ORDER = 4
METHOD_REVISION = 'bie_dense_spline_v2'
LOSS_DECREASE = 2e-5
ALGEBRA_LIMIT = 1e-8


@dataclass
class Audit:
    serial: int
    curves: tuple
    polygons: list
    parent: np.ndarray
    panels: np.ndarray
    predicted: dict
    loss: float
    elapsed: float
    fields: dict


def _items(curves, parent, panels):
    boundaries = [bie.Boundary(c.points, index + 1, int(parent[index]), panels=int(panels[index]))
                  for index, c in enumerate(curves)]
    epsilon = np.r_[1.0, [c.epsilon for c in curves]]
    return boundaries, epsilon


def _panels(curves, polygons, parent, wavelength):
    epsilon = np.r_[1.0, [c.epsilon for c in curves]]
    return np.asarray([
        max(len(c.points), int(np.ceil(2.7 * polygon.length *
                                    np.sqrt(max(c.epsilon, epsilon[parent[index]])) / wavelength)))
        for index, (c, polygon) in enumerate(zip(curves, polygons))
    ], dtype=int)


def _state_prediction(state):
    for name in ('prediction', 'value', 'ports_value'):
        value = getattr(state, name, None)
        if value is not None and not callable(value):
            return np.asarray(value)
    if hasattr(state, 'receiver') and hasattr(state, 'density'):
        return (state.receiver.matrix @ state.density).T
    raise AttributeError('BIE state has no public port prediction')


def _save(path, values):
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def _json_numeric(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


class Inversion:
    def __init__(self, observation, seconds, output_dir, started=None, cpu_started=None):
        self.observation = observation
        self.seconds = float(seconds)
        self.started = perf_counter() if started is None else started
        self.cpu_started = process_time() if cpu_started is None else cpu_started
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        candidates_dir = self.output_dir / 'candidates'
        candidates_dir.mkdir(exist_ok=True)
        if (self.output_dir / 'trace.json').exists() or any(candidates_dir.iterdir()):
            raise FileExistsError(f'inversion output already contains a trajectory: {self.output_dir}')
        self.measured = observation.metric(observation.measured)
        self.energy = float(np.vdot(self.measured, self.measured).real)
        self.events = []
        self.selected = None
        self.next_audit = 0
        self.deadline_stop = False

    def clock(self):
        return perf_counter() - self.started

    def remaining(self):
        return self.seconds - self.clock()

    def record(self, kind, before, **details):
        self.events.append(dict(kind=kind, wall_start_s=before, wall_end_s=self.clock(),
                                cpu_end_s=process_time() - self.cpu_started, **details))

    def predict(self, boundaries, epsilon, pol, store_state):
        observation = self.observation
        ports = observation.ports(pol)
        state = None
        relative_residual = None
        if not boundaries:
            prediction = np.zeros_like(observation.measured[pol])
            relative_residual = 0.0
        elif store_state and hasattr(bie, 'solve_state'):
            state = bie.solve_state(boundaries, epsilon, observation.k0, ports, order=ORDER)
            prediction = _state_prediction(state)
            residual = getattr(state, 'relative_residual', getattr(state, 'residual', None))
            if residual is not None:
                relative_residual = float(np.max(residual))
        else:
            prediction = bie.value(boundaries, epsilon, observation.k0, ports, order=ORDER)
        prediction = prediction * observation.gains[pol][:, None]
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f'{pol} full-wave prediction is nonfinite')
        if relative_residual is not None and relative_residual > ALGEBRA_LIMIT:
            raise FloatingPointError(f'{pol} BIE algebra relative residual {relative_residual:g}')
        return prediction, state, relative_residual

    def candidate(self, curves, stage, **details):
        before = self.clock()
        if before >= self.seconds:
            self.deadline_stop = True
            return None
        curves = tuple(curves)
        wavelength = self.observation.wavelength
        polygons, parent, error = inspect(curves, self.observation.roi, wavelength,
                                          epsilon_bounds=self.observation.epsilon_bounds)
        if error:
            self.record('geometry_rejected', before, stage=stage, reason=error, **details)
            return None
        panels = _panels(curves, polygons, parent, wavelength)
        # The same computational support bound applies for every polarization and specimen.
        if panels.sum() > 220:
            self.record('geometry_rejected', before, stage=stage, reason='panel work limit',
                        panels=panels.tolist(), **details)
            return None
        fields, predicted, defects = {}, {}, {}
        serial = self.next_audit
        self.next_audit += 1
        boundaries, epsilon = _items(curves, parent, panels)
        error = None
        for pol in self.observation.measured:
            if self.remaining() <= 0:
                error = 'wall budget expired before all polarization audits finished'
                self.deadline_stop = True
                break
            try:
                predicted[pol], fields[pol], defects[pol] = self.predict(boundaries, epsilon, pol, True)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exception:
                error = f'{pol} {type(exception).__name__}: {exception}'
                break
        if error:
            self.record('audit_failed', before, serial=serial, stage=stage, reason=error,
                        panels=panels.tolist(), audited_pols=list(predicted), **details)
            return None
        residual = self.observation.metric(predicted) - self.measured
        loss = float(np.vdot(residual, residual).real)
        elapsed = self.clock()
        eligible = elapsed <= self.seconds
        previous_loss = self.selected.loss if self.selected is not None else np.inf
        improves = bool(loss < previous_loss)
        selected = bool(eligible and improves)
        objective = 0.5 * loss / max(self.energy, np.finfo(float).tiny)
        if not eligible:
            self.deadline_stop = True
        result = Audit(serial, curves, polygons, parent, panels, predicted, loss, elapsed, fields)
        if selected:
            self.selected = result
        self.record('physical_audit', before, serial=serial, stage=stage, eligible=eligible,
                    objective=objective, whitened_squared=loss, selected=selected,
                    algebra_relative_residual=defects,
                    relative_noisy_train={
                        pol: float(np.linalg.norm((predicted[pol] - self.observation.measured[pol])
                                                  [self.observation.masks[pol]]) /
                                   max(1e-15, np.linalg.norm(self.observation.measured[pol]
                                                             [self.observation.masks[pol]])))
                        for pol in predicted
                    }, panels=panels.tolist(), audit_completed_wall_s=elapsed,
                    **topology(curves, parent), **details)
        payload = flatten(curves, parent, panels)
        payload.update(k0=self.observation.k0, objective=objective, whitened_squared=loss,
                       method_revision=METHOD_REVISION,
                       audit_wall_s=elapsed, eligible=eligible)
        payload.update({f'train_prediction_{pol.lower()}': value for pol, value in predicted.items()})
        _save(self.output_dir / 'candidates' / f'{serial:04d}.npz', payload)
        return result if eligible else None

    def initialize(self):
        self.candidate((), 'vacuum')
        if self.remaining() <= 0.1:
            return
        before = self.clock()
        axes, maps = birth_maps(self.observation, self.observation.measured, self.observation.metric)
        self.record('born_initialization', before, grid_shape=list(maps[0].shape),
                    maps=['whitened matched field', 'box constrained Born'])
        x, y = axes
        width = self.observation.wavelength
        xx, yy = np.meshgrid(x, y)
        edge = np.minimum.reduce((xx - x[0], x[-1] - xx, yy - y[0], y[-1] - yy))
        taper = np.clip(edge / (0.09 * width), 0.0, 1.0)
        alternatives = []
        for fractions, (category, image) in zip(((.76, .53, .31), (.70, .46, .24)),
                                                zip(('matched', 'projected'), maps)):
            image = np.maximum(image, 0.0) * taper
            peak = float(image.max())
            if peak <= 0:
                continue
            for fraction in fractions:
                curves = contour_initialization(axes, image, fraction * peak, 2.8, width)
                if curves:
                    alternatives.append((category, fraction, curves))
        self.record('initial_contours', before, proposals=[
            dict(map=kind, fraction=fraction, interfaces=len(curves))
            for kind, fraction, curves in alternatives
        ])
        best = []
        starts_deadline = min(0.24 * self.seconds, max(0.0, self.remaining()))
        indicator = maps[0] * taper
        row, column = np.unravel_index(np.argmax(indicator), indicator.shape)
        center = (x[column], y[row])
        # Bounded disks at the first data-driven maximum sharpen the main lobe
        # of the diffraction-limited initializer without assigning a component count.
        for radius, epsilon in ((0.14, 3.2), (0.22, 2.75), (0.30, 2.10), (0.115, 5.3)):
            if self.clock() > starts_deadline and len(best) >= 2:
                break
            epsilon = min(epsilon, self.observation.epsilon_bounds[1])
            curves = (circle(center, radius * width, epsilon),)
            trial = self.candidate(curves, 'initial_peak_disk', center=list(center),
                                   radius=radius * width, epsilon_seed=epsilon)
            if trial is not None and trial.curves:
                best.append((trial.loss, 'peak_disk', radius, trial.curves))
        for category, fraction, curves in alternatives:
            if best and self.clock() > starts_deadline:
                break
            epsilon = min(1.9, self.observation.epsilon_bounds[1])
            moderate = tuple(type(c)(c.points, epsilon if c.epsilon > 1 else 1.0) for c in curves)
            trial = self.candidate(moderate, 'initial', map=category, fraction=fraction, epsilon_seed=epsilon)
            if trial is not None and trial.curves:
                best.append((trial.loss, category, fraction, trial.curves))
        for _, category, fraction, original in sorted(best, key=lambda item: item[0])[:2]:
            for epsilon in (1.65, 4.8):
                if self.clock() > starts_deadline:
                    break
                epsilon = min(epsilon, self.observation.epsilon_bounds[1])
                curves = tuple(type(c)(c.points, epsilon if c.epsilon > 1 else 1.0)
                               for c in original)
                self.candidate(curves, 'initial_material', map=category,
                               fraction=fraction, epsilon_seed=epsilon)

    def reaches_noise(self):
        # Point-source experiments weight by empty-scene calibration mismatch,
        # which estimates model discrepancy rather than independent target noise.
        return (self.observation.source_kind == 'plane' and self.selected is not None
                and self.selected.loss <= 1.06**2 * 2 * self.measured.size)

    def differentiate(self, state, modes, stage):
        before = self.clock()
        curves, parent = state.curves, state.parent
        boundaries, epsilon = _items(curves, parent, state.panels)
        ncurve = len(curves)
        nmodes = 1 + 2 * modes
        material = [j for j, c in enumerate(curves) if c.epsilon > 1 or parent[j] == 0]
        nparam = nmodes * ncurve + len(material)
        displacements = [np.zeros((nparam, len(c.points), 2)) for c in curves]
        epsilon_directions = np.zeros((nparam, ncurve + 1))
        orders = np.tile(np.r_[0.0, np.repeat(np.arange(1, modes + 1), 2)], ncurve)
        wavelengths = self.observation.wavelength
        weights = np.r_[1.0 + 0.12 * orders**2, np.ones(len(material))]
        for j, c in enumerate(curves):
            tangent_normal = normals(c)
            t = 2 * np.pi * np.arange(len(c.points)) / len(c.points)
            scale = wavelengths * 0.075
            cols = [np.ones(len(t))]
            for freq in range(1, modes + 1):
                cols.extend((np.sqrt(2) * np.cos(freq * t), np.sqrt(2) * np.sin(freq * t)))
            displacements[j][j * nmodes:(j + 1) * nmodes] = (
                scale * np.asarray(cols)[..., None] * tangent_normal[None, ...])
        for index, j in enumerate(material):
            epsilon_directions[nmodes * ncurve + index, j + 1] = 0.85
        predictions, blocks = {}, {}
        try:
            for pol in self.observation.measured:
                if self.remaining() <= 0:
                    self.deadline_stop = True
                    break
                prediction, derivative = bie.value_jac(
                    boundaries, epsilon, self.observation.k0, self.observation.ports(pol),
                    displacements, epsilon_directions, order=ORDER)
                gain = self.observation.gains[pol]
                predictions[pol] = prediction * gain[:, None]
                blocks[pol] = derivative * gain[:, None, None]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exception:
            self.record('jacobian_failed', before, stage=stage, parent_audit=state.serial,
                        modes=modes, reason=f'{type(exception).__name__}: {exception}')
            return None
        if len(blocks) != len(self.observation.measured):
            self.record('jacobian_failed', before, stage=stage, parent_audit=state.serial,
                        modes=modes, reason='wall budget expired during Jacobian')
            return None
        matrix = self.observation.metric(blocks)
        vector = self.observation.metric(predictions) - self.measured
        consistency = np.linalg.norm(
            self.observation.metric(predictions) - self.observation.metric(state.predicted)
        ) / max(1e-15, np.linalg.norm(self.observation.metric(state.predicted)))
        self.record('jacobian', before, stage=stage, parent_audit=state.serial,
                    modes=modes, parameters=nparam, forward_consistency=float(consistency))
        finite = np.isfinite(matrix).all() and np.isfinite(vector).all()
        return (matrix, vector, displacements, epsilon_directions, weights) if finite else None

    def shape_step(self, modes, trust, stage):
        state = self.selected
        if self.remaining() <= 0 or state is None or not state.curves:
            return False
        modes = min(modes, min((len(c.points) - 1) // 2 for c in state.curves))
        entry = self.differentiate(state, modes, stage)
        if entry is None:
            return False
        matrix, vector, dr, de, weights = entry
        before = self.clock()
        real_matrix = np.vstack((matrix.real, matrix.imag))
        real_vector = np.r_[vector.real, vector.imag]
        hessian = real_matrix.T @ real_matrix
        gradient = real_matrix.T @ real_vector
        diagonal = max(float(np.median(np.diag(hessian))), 1e-12)
        damping = diagonal * 0.055
        try:
            direction = np.linalg.solve(hessian + damping * np.diag(weights**2), -gradient)
        except np.linalg.LinAlgError:
            self.record('gn_failed', before, stage=stage, parent_audit=state.serial,
                        reason='regularized normal equations singular')
            return False
        point_delta = [np.einsum('p,pmd->md', direction, d) for d in dr]
        eps_delta = (direction @ de)[1:]
        max_move = max((np.linalg.norm(d, axis=1).max() for d in point_delta), default=0.0)
        radius = trust * self.observation.wavelength
        step_cap = min(1.0, radius / max(radius, max_move), 1.2 / max(1.2, np.max(np.abs(eps_delta))))
        self.record('gn_proposal', before, stage=stage, parent_audit=state.serial, modes=modes,
                    max_normal_motion=float(max_move * step_cap), epsilon_delta=(step_cap * eps_delta).tolist())
        for multiplier in (1.0, 0.5, 0.25, 0.125):
            if self.remaining() <= 0:
                break
            step = float(step_cap * multiplier)
            proposal = reshape(state.curves, point_delta, eps_delta, step, self.observation.epsilon_bounds)
            trial = self.candidate(proposal, stage, parent_audit=state.serial, modes=modes, step=step)
            if trial is not None and (state.loss - trial.loss) / max(self.energy, 1e-15) >= LOSS_DECREASE:
                return True
        return self.selected is not state

    def topology_fields(self, state, pol, points):
        observation = self.observation
        cached = state.fields[pol]
        if cached is None or not hasattr(cached, 'field') or not hasattr(bie, 'solve_state'):
            return free_fields(observation, pol, points), 'vacuum steering at current residual'
        if self.remaining() <= 0.2:
            return free_fields(observation, pol, points), 'vacuum steering after deadline estimate'
        boundaries, epsilon = _items(state.curves, state.parent, state.panels)
        inc, grad_inc = cached.field(points, gradients=True)
        gains = observation.gains[pol]
        inc = inc * gains
        grad_inc = grad_inc * gains[None, :, None]
        receivers = observation.receivers
        if pol == 'TM':
            reciprocal_state = bie.solve_state(boundaries, epsilon, observation.k0,
                                                observation.ports(pol, receivers, 'point'), order=ORDER)
            rec, grad_rec = reciprocal_state.field(points, gradients=True)
        else:
            radial = observation.receiver_directions
            reciprocal = bie.solve_state(boundaries, epsilon, observation.k0,
                                         bie.Ports(receivers, observation.receivers, pol, source_kind='dipole',
                                                   source_directions=radial,
                                                   receiver_directions=np.column_stack((-radial[:, 1],
                                                                                       radial[:, 0]))),
                                         order=ORDER)
            rec, grad_rec = reciprocal.field(points, gradients=True)
            rec *= -1j / observation.k0
            grad_rec *= -1j / observation.k0
        return (inc, grad_inc, rec, grad_rec), 'distorted BIE fields'

    def topology_scores(self, state):
        before = self.clock()
        observation = self.observation
        _, points = grid(observation.roi, observation.wavelength, pitch=.095, max_count=39)
        margins = clearance(points, state.polygons, observation.roi)
        keep = margins > 0.055 * observation.wavelength
        points, margins = points[keep], margins[keep]
        if not len(points):
            self.record('topological_score', before, parent_audit=state.serial, points=0)
            return []
        region = material_ids(points, state.polygons)
        epsilon = np.r_[1.0, [c.epsilon for c in state.curves]]
        host = epsilon[region]
        residual = self.observation.metric(state.predicted) - self.measured
        fields, methods = {}, {}
        for pol in observation.measured:
            if self.remaining() <= 0:
                self.record('topological_score', before, parent_audit=state.serial,
                            points=len(points), methods=methods, proposed=0,
                            reason='wall budget expired during reciprocal solves')
                return []
            try:
                fields[pol], methods[pol] = self.topology_fields(state, pol, points)
            except (AttributeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exception:
                fields[pol] = free_fields(observation, pol, points)
                methods[pol] = f'vacuum steering fallback: {type(exception).__name__}: {exception}'
        all_proposals = {}
        targets = sorted(set(np.minimum((1.0, 2.35, 4.0, 6.15), observation.epsilon_bounds[1])))
        for target in targets:
            candidate = np.full_like(host, target)
            blocks = {
                pol: derivative_epsilon(observation, pol, host, candidate, current).transpose(1, 2, 0)
                for pol, current in fields.items()
            }
            atoms = observation.metric(blocks)
            dphi = np.real(residual.conj() @ atoms)
            norm2 = np.sum(np.abs(atoms)**2, axis=0)
            fitted_area = -dphi / np.maximum(norm2, 1e-15)
            upper = np.minimum(.225 * observation.wavelength, 0.67 * margins)
            radii = np.minimum(np.maximum(np.sqrt(np.maximum(0.0, fitted_area) / np.pi),
                                           0.046 * observation.wavelength), upper)
            area = np.pi * radii**2
            benefits = -2 * dphi * area - norm2 * area**2
            choices = {'hole': (host > 1) & (target == 1),
                       'external_inclusion': (region == 0) & (target > 1),
                       'cavity_inclusion': (region != 0) & (host == 1) & (target > 1),
                       'embedded_dielectric': (host > 1) & (target > 1) & (np.abs(host - target) > .40)}
            for kind, allowed in choices.items():
                valid = np.flatnonzero(allowed & (benefits > 0) & (dphi < 0))
                take = valid[np.argsort(benefits[valid])[-6:][::-1]]
                all_proposals.setdefault(kind, []).extend(
                    (float(benefits[i]), float(dphi[i]), points[i], float(radii[i]),
                     target, int(region[i]), float(host[i])) for i in take
                )
        proposals = []
        for kind, options in all_proposals.items():
            locations = []
            for benefit, score, center, radius, target, region_id, host_eps in sorted(
                    options, key=lambda item: -item[0]):
                if any(np.linalg.norm(center - previous) < 0.13 * observation.wavelength
                       for previous in locations):
                    continue
                locations.append(center)
                proposals.append((benefit, kind, score, center, radius, target, region_id, host_eps))
                if len(locations) >= 2:
                    break
        self.record('topological_score', before, parent_audit=state.serial, points=len(points),
                    methods=methods, proposed=len(proposals))
        return sorted(proposals, key=lambda item: -item[0])

    def topology_step(self, cycle):
        current = self.selected
        if current is None or self.remaining() <= 0:
            return False
        before = self.clock()
        curves, polygons, parent = current.curves, current.polygons, current.parent
        wavelength = self.observation.wavelength
        proposals = []
        # Small-disks use the signed residual derivative. Boolean macro-events
        # propose changes the local disk asymptotic cannot represent.
        scores = self.topology_scores(current)
        for benefit, kind, score, center, radius, target, region_id, host_eps in scores:
            child = circle(center, radius, target, count=10)
            proposals.append((kind, curves + (child,), dict(predicted_objective_drop=benefit,
                              signed_area_derivative=score, position=center.tolist(), radius=radius,
                              host_region=region_id, epsilon_from=host_eps, epsilon_to=target)))
        for j in sorted(range(len(curves)), key=lambda idx: polygons[idx].area)[:4]:
            proposals.append(('fill_hole' if curves[j].epsilon == 1 else 'delete',
                              delete_region(curves, parent, j), dict(loop=j)))
            if np.any(parent == j + 1):
                promoted = tuple(c for i, c in enumerate(curves) if i != j)
                proposals.append(('delete_interface_retain_children', promoted, dict(loop=j)))
        pairs = sorted(
            (polygons[i].distance(polygons[j]), i, j)
            for i, j in itertools.combinations(range(len(curves)), 2)
            if parent[i] == parent[j] and (curves[i].epsilon == 1) == (curves[j].epsilon == 1)
            and abs(curves[i].epsilon - curves[j].epsilon) <= 1.5
        )
        for gap, i, j in pairs[:2]:
            if gap > 0.24 * wavelength:
                break
            result = merge_regions(curves, polygons, (i, j), 0.097 * wavelength, wavelength)
            if result is not None:
                proposals.append(('merge', result, dict(loops=[i, j], edge_gap=gap)))
            else:
                self.record('event_recontour_rejected', self.clock(), event='merge', loops=[i, j],
                            parent_audit=current.serial)
        internal_voids = sorted(
            (polygons[j].boundary.distance(polygons[outside - 1].boundary), outside - 1, j)
            for j, outside in enumerate(parent) if outside and curves[j].epsilon == 1
            and curves[outside - 1].epsilon > 1
        )
        if internal_voids:
            gap, outer, inner = internal_voids[0]
            if gap < .23 * wavelength:
                outer = int(outer)
                result = open_void(curves, polygons, outer, inner, .075 * wavelength, wavelength)
                if result is not None:
                    proposals.append(('open_cavity', result, dict(loops=[outer, inner], wall_width=gap)))
        large = sorted(range(len(curves)), key=lambda j: -polygons[j].area)
        for j in large[:2]:
            if polygons[j].area < np.pi * (.15 * wavelength)**2:
                continue
            if curves[j].epsilon > 1:
                closed = seal_mouth(curves, polygons, j, .065 * wavelength, wavelength)
                if closed is not None:
                    proposals.append(('close_cavity', closed, dict(loop=j)))
            points = sampled(curves[j])
            mean = np.asarray(polygons[j].centroid.coords[0])
            _, vectors = np.linalg.eigh(np.cov(points.T))
            normal = vectors[:, cycle % 2]
            result = carve_split(curves, polygons, j, mean, normal, 0.070 * wavelength, wavelength)
            if result is not None:
                proposals.append(('split' if curves[j].epsilon > 1 else 'split_void', result,
                                  dict(loop=j, cut_center=mean.tolist(), cut_direction=normal.tolist())))
            else:
                self.record('event_recontour_rejected', self.clock(), event='split', loop=j,
                            parent_audit=current.serial)
        self.record('event_batch', before, parent_audit=current.serial, cycle=cycle,
                    proposed=[p[0] for p in proposals])
        # Rotate which geometric change gets first review when the clock is short.
        if cycle % 3 == 2:
            proposals.sort(key=lambda item: -int(item[0] in ('split', 'split_void', 'merge', 'delete',
                                                              'open_cavity', 'close_cavity')))
        limit = min(self.seconds, self.clock() + max(0.5, 0.24 * self.remaining()))
        for kind, trial_curves, detail in proposals:
            if self.clock() > limit:
                break
            self.candidate(trial_curves, 'topology', event=kind, parent_audit=current.serial, **detail)
        return self.selected is not current

    def refine_controls(self, desired_count):
        current = self.selected
        before = self.clock()
        if current is None or not current.curves or self.remaining() <= 0:
            return
        curves = []
        for curve in current.curves:
            count = max(len(curve.points), desired_count)
            if count == len(curve.points):
                curves.append(curve)
            else:
                from shape_geometry import spline
                points = spline(curve.points)(np.arange(count) / count)
                curves.append(type(curve)(points, curve.epsilon))
        if all(new is old for new, old in zip(curves, current.curves)):
            return
        # Remeshing a curve can marginally perturb the interpolated spline.
        # It must itself win the exact TRAIN audit before being selected.
        self.candidate(curves, 'refine_controls', parent_audit=current.serial, controls=desired_count)
        self.record('remesh', before, parent_audit=current.serial, controls=desired_count,
                    selected_audit=self.selected.serial)

    def run(self):
        self.initialize()
        idle = 0
        iteration = 0
        while self.remaining() > 0.1 and idle < 4 and not self.reaches_noise():
            mode = 1 if iteration < 2 else (2 if iteration < 5 else (4 if iteration < 9 else 6))
            trust = 0.16 if iteration < 4 else (0.097 if iteration < 9 else 0.066)
            updated = self.shape_step(mode, trust, 'shape_gn')
            event_updated = False
            if self.remaining() > 0.15 and not self.reaches_noise() and (iteration % 4 == 3 or not updated):
                event_updated = self.topology_step(iteration)
            if self.remaining() > 0.15 and iteration in (5, 9):
                self.refine_controls(16 if iteration == 5 else 24)
            idle = 0 if updated or event_updated else idle + 1
            iteration += 1
        if self.remaining() <= .1 or self.deadline_stop:
            stop = 'wall_limit'
        else:
            stop = 'train_noise_discrepancy' if self.reaches_noise() else 'train_lack_of_improvement'
        return self.finish(stop)

    def finish(self, stop):
        selected = self.selected
        selected_objective = None
        if selected is not None:
            selected_objective = 0.5 * selected.loss / max(self.energy, np.finfo(float).tiny)
            payload = flatten(selected.curves, selected.parent, selected.panels)
            payload.update(k0=self.observation.k0, objective=selected_objective,
                           whitened_squared=selected.loss, audit_wall_s=selected.elapsed,
                           method_revision=METHOD_REVISION,
                           eligible=True, selected_audit=selected.serial)
            payload.update({f'train_prediction_{pol.lower()}': value
                            for pol, value in selected.predicted.items()})
            _save(self.output_dir / 'selected.npz', payload)
        audits = [event for event in self.events if event['kind'] == 'physical_audit' and event['eligible']]
        prefixes = []
        for deadline in sorted({time for time in (10, 20, 30, self.seconds) if time <= self.seconds}):
            prefix = [event for event in audits if event['audit_completed_wall_s'] <= deadline]
            winner = min(prefix, key=lambda event: (event['objective'], event['serial'])) if prefix else None
            prefixes.append(dict(wall_budget_s=deadline, audits=len(prefix),
                                 selected_audit=None if winner is None else winner['serial'],
                                 selected_objective=None if winner is None else winner['objective'],
                                 selected_wall_s=None if winner is None else winner['audit_completed_wall_s']))
        receipt = dict(method='bie', method_revision=METHOD_REVISION,
                       polarizations=list(self.observation.measured), wall_budget_s=self.seconds,
                       wall_actual_s=self.clock(), cpu_actual_s=process_time() - self.cpu_started,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       epsilon_bounds=list(self.observation.epsilon_bounds), prefixes=prefixes,
                       selected_audit=None if selected is None else selected.serial,
                       noise_model='per-polarization real component scale and valid TRAIN mask',
                       selected_objective=selected_objective,
                       selected_whitened_squared=None if selected is None else selected.loss,
                       state_residual_limit=ALGEBRA_LIMIT,
                       selected_wall_s=None if selected is None else selected.elapsed,
                       stop=stop, events=self.events)
        path = self.output_dir / 'trace.json'
        stage = path.with_suffix('.partial.json')
        stage.write_text(json.dumps(receipt, indent=2, allow_nan=False, default=_json_numeric) + '\n')
        stage.replace(path)
        return receipt


def invert(observation, *, mode, wall_seconds, output_dir, wall_started=None, cpu_started=None):
    before = perf_counter() if wall_started is None else wall_started
    cpu = process_time() if cpu_started is None else cpu_started
    if mode not in ('tm', 'dual'):
        raise ValueError('mode must be tm or dual')
    if not 0 < wall_seconds:
        raise ValueError('positive wall budget required')
    if not isinstance(observation, Observation):
        observation = Observation.read(observation, mode)
    return Inversion(observation, wall_seconds, output_dir, started=before, cpu_started=cpu).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observation', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--mode', choices=('tm', 'dual'), required=True)
    parser.add_argument('--wall-seconds', type=float, required=True)
    args = parser.parse_args()
    external = os.environ.get('DIR1_CLOCK_START_NS')
    result = invert(args.observation, mode=args.mode, wall_seconds=args.wall_seconds,
                    output_dir=args.output_dir,
                    wall_started=None if external is None else int(external) * 1e-9,
                    cpu_started=None if external is None else 0.0)
    print(json.dumps({key: value for key, value in result.items() if key != 'events'},
                     allow_nan=False, default=_json_numeric), flush=True)


if __name__ == '__main__':
    main()
