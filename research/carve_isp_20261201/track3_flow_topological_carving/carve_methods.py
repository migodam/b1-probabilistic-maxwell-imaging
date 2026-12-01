"""Shared compensation and controlled geometric proposals."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage
from carve_physics import EditDictionary, ExactTM, norm


METHODS = ("voxel", "a_td", "b_euler", "b_heun", "c_local", "c_absorption",
           "c_frequency", "c_frequency_unbound", "d_block", "d_margin", "d_amplitude")
CROSS_BAND_METHODS = {"c_frequency", "c_frequency_unbound"}


@dataclass(frozen=True)
class CarvingConfig:
    epochs: int = 24
    gain_absolute: float = 1.e-10
    pitch_fraction: float = .115
    max_pool: int = 7
    minimum_contrast: float = .45


@dataclass(frozen=True)
class Proposal:
    indices: np.ndarray
    delta: np.ndarray
    linear: float
    kind: str


def projected_direction(audit, state, gradient, sigma=0., *, speed=1.):
    slope = np.asarray(gradient).reshape(audit.case.shape)
    if sigma:
        slope = ndimage.gaussian_filter(slope, sigma=sigma, mode="nearest")
    step = np.where(audit.roi, -slope.ravel(), 0.)
    step[(state.material <= audit.case.lower + 1.e-12) & (step < 0)] = 0.
    step[(state.material >= audit.case.upper - 1.e-12) & (step > 0)] = 0.
    q = np.quantile(np.abs(step[audit.roi]), .90)
    return np.clip(step * speed / max(q, 1.e-25), -2. * speed, 2. * speed)


def _is_better(candidate, state, config):
    return candidate is not None and candidate.loss < state.loss - config.gain_absolute


def _linear_repair(audit, state, gradient, config, stage, sigma=0.):
    speed = .85 if audit.case.n <= 1600 else .55
    direction = projected_direction(audit, state, gradient, sigma, speed=speed)
    for length in (1., .5, .25, .125):
        if audit.left <= 0 or not np.any(direction):
            break
        candidate = audit.try_material(state.material + length * direction, stage, initial=state.current)
        if _is_better(candidate, state, config):
            return candidate
    return state


def compensate(audit):
    """Fit a filled, piecewise-uniform seed to public migration energy."""
    c = audit.case
    background = audit.try_material(c.historical_start, "compensation_background")
    if background is None:
        return None, .9
    backscatter = audit.apply_ports_adjoint(c.Y)
    field_score = np.abs(np.sum(c.B.conj() * backscatter, axis=1)).reshape(c.shape)
    sigma = max(.75, min(2., c.shape[0] / 33.))
    envelope = ndimage.gaussian_filter(field_score, sigma=sigma, mode="nearest")
    region = audit.roi.reshape(c.shape)
    active = (envelope >= np.quantile(envelope[region], .80)) & region
    groups, n = ndimage.label(active)
    sizes = np.bincount(groups.ravel(), minlength=n + 1)
    sizes[0] = 0
    major = np.argsort(-sizes, kind="stable")[:2]
    active = np.isin(groups, major[major > 0])
    active = ndimage.binary_fill_holes(ndimage.binary_closing(active, iterations=1))
    active = (ndimage.binary_dilation(active) & region).ravel()
    original, chosen = background, 1.25
    for level in (.65, 1.35, 2.70, 4.50):
        if audit.left < .05 or (c.n >= 3600 and audit.last_solve_s > max(.1, audit.left * .35)):
            break
        trial = audit.try_material(np.where(active, level, c.lower), f"compensation_fit_{level:g}",
                                  initial=original.current)
        if trial is not None and trial.loss < original.loss:
            original, chosen = trial, level
    audit.stages["compensation"] = dict(proposed_support=int(active.sum()), level=chosen,
                                         nontrivial=original is not background,
                                         cpu_s=audit.elapsed, loss=original.loss)
    return original, chosen


@lru_cache(maxsize=8)
def _disk(radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return x*x + y*y <= radius*radius


def _rank_centers(values, eligible, radius, limit):
    listed = np.flatnonzero(eligible.ravel())
    ordered = listed[np.argsort(values.ravel()[listed], kind="stable")]
    winners = []
    for j in ordered:
        y, x = np.unravel_index(j, values.shape)
        if all((y - cy)**2 + (x - cx)**2 > (1.7 * radius)**2 for cy, cx in winners):
            winners.append((y, x))
        if len(winners) == limit:
            break
    return winners


def _patch(center, disk, allowed):
    y, x = center
    local_y, local_x = np.nonzero(disk)
    ys, xs = local_y + y - len(disk) // 2, local_x + x - len(disk) // 2
    valid = (ys >= 0) & (ys < allowed.shape[0]) & (xs >= 0) & (xs < allowed.shape[1])
    ys, xs = ys[valid], xs[valid]
    valid = allowed[ys, xs]
    return np.ravel_multi_index((ys[valid], xs[valid]), allowed.shape)


def proposal_pool(audit, state, gradient, level, config, phase):
    c = audit.case
    roi = audit.roi.reshape(c.shape)
    mat = state.material.reshape(c.shape)
    g = np.asarray(gradient).reshape(c.shape)
    electrical = c.roi_L * c.k0 / (2 * np.pi)
    radius = int(np.clip(round(c.shape[0] / electrical * config.pitch_fraction), 1, 2))
    inside = (mat > max(c.lower + .15, .32 * level)) & roi
    outside = ~inside & roi
    disk = _disk(radius)
    families = []
    if phase == "hole":
        interior = inside & (ndimage.distance_transform_edt(inside) >= radius + .6)
        exterior = outside & (ndimage.distance_transform_edt(outside) >= radius + .6)
        families += [("nucleate_hole", interior, inside, c.lower),
                     ("nucleate_core", exterior, outside, level)]
    else:
        inner_band = inside & ~ndimage.binary_erosion(inside)
        outer_band = outside & ndimage.binary_dilation(inside)
        families += [("shape_erode", inner_band, inner_band, c.lower),
                     ("shape_dilate", outer_band, outer_band, level)]
    result = []
    for tag, centers, allowed, target in families:
        delta_map = np.where(allowed, target - mat, 0.)
        approximate = ndimage.convolve(g * delta_map, disk.astype(float), mode="constant")
        for center in _rank_centers(approximate, centers, radius, 3):
            indices = _patch(center, disk, allowed)
            delta = (target - state.material[indices]).astype(float)
            nonzero = np.abs(delta) > 1.e-12
            indices, delta = indices[nonzero], delta[nonzero]
            if len(indices) and np.max(np.abs(delta)) >= config.minimum_contrast:
                result.append(Proposal(indices, delta, float(np.dot(g.ravel()[indices], delta)), tag))
    return sorted(result, key=lambda p: p.linear)[:config.max_pool]


def _analytic_amplitude(audit, state, dictionary, indices):
    """Stationary real amplitudes of the scalar-cell exact data loss."""
    residual = state.prediction - audit.case.Y
    answer = []
    for index in indices:
        j = np.searchsorted(dictionary.support, index)
        k = dictionary.interaction[j, j]
        v = np.where(audit.case.mask,
                     dictionary.receiver[:, j, None] * state.field[index, None, :], 0.)
        h = np.vdot(residual, v)
        p = h.real
        q = .5 * np.vdot(v, v).real - np.real(h * k.conjugate())
        coefficients = np.array([-(p * abs(k)**2 + 2*q*k.real), 2*q, p])
        scale = np.max(np.abs(coefficients))
        if scale == 0:
            continue
        coefficients = np.where(np.abs(coefficients) > 1.e-13*scale, coefficients, 0.)
        roots = np.roots(coefficients)
        material = state.material[index]
        low, high = audit.case.lower - material, audit.case.upper - material
        candidates = [low, high] + [float(z.real) for z in roots if abs(z.imag) <= 1.e-9]
        for value in sorted(set(candidates)):
            if low <= value <= high and abs(value) > 1.e-8 and abs(1 - k*value) > 1.e-5:
                answer.append((int(index), float(value)))
    return answer


def geometric_step(audit, state, gradient, level, config, phase, rank, *, stage):
    pool = proposal_pool(audit, state, gradient, level, config, phase)
    if rank == "linear":
        for p in pool[:2]:
            candidate = state.material.copy()
            candidate[p.indices] += p.delta
            result = audit.try_material(candidate, f"{stage}_{p.kind}", initial=state.current)
            if _is_better(result, state, config):
                return result
        return state
    if not pool:
        return state
    amplitude_indices = np.empty(0, dtype=int)
    if rank == "amplitude":
        eligible = np.flatnonzero(audit.roi & (np.abs(gradient) > 1.e-20))
        amplitude_indices = eligible[np.argsort(-np.abs(gradient[eligible]), kind="stable")[:3]]
    indices = np.unique(np.concatenate([p.indices for p in pool] + [amplitude_indices]))
    dictionary = EditDictionary(audit, state, indices)
    if dictionary.resolvent is None:
        audit.counts["local_dictionary_fallbacks"] += 1
        return geometric_step(audit, state, gradient, level, config, phase, "linear", stage=stage+"_fallback")
    for index, value in _analytic_amplitude(audit, state, dictionary, amplitude_indices):
        pool.append(Proposal(np.array([index]), np.array([value]), float(gradient[index]*value), "local_amplitude"))
    responses = []
    for p in pool:
        response = dictionary.evaluate(p.indices, p.delta)
        if response is not None:
            responses.append((response, p))
    if not responses:
        return geometric_step(audit, state, gradient, level, config, phase, "linear", stage=stage+"_fallback")
    responses.sort(key=lambda entry: entry[0].finite_loss)
    alternatives = []
    epsilon = audit.case.delta if audit.case.delta and audit.case.delta > 0 else None
    for response, p in responses:
        norm_change = norm(response.prediction - state.prediction)
        radius = None if epsilon is None else epsilon * norm_change / audit.normalizer
        gain = state.loss - response.finite_loss
        alternatives.append(dict(kind=p.kind, support=p.indices.tolist(), linear=p.linear,
                                 born_loss=response.born_loss, exact_loss=response.finite_loss,
                                 state_gain=gain, robust_radius=radius, condition=response.condition,
                                 small_system_residual=response.mutation_residual))
    linear_best = min(range(len(alternatives)), key=lambda j: alternatives[j]["linear"])
    born_best = min(range(len(alternatives)), key=lambda j: alternatives[j]["born_loss"])
    runner_up = responses[min(1, len(responses) - 1)][0]
    first_gap = runner_up.finite_loss - responses[0][0].finite_loss
    first_radius = (None if epsilon is None else
                    epsilon * norm(runner_up.prediction - responses[0][0].prediction) / audit.normalizer)
    row = dict(stage=stage, baseline_loss=state.loss, candidates=alternatives, exact_index=0,
               linear_index=linear_best, born_index=born_best, cpu_s=audit.elapsed,
               first_gap_to_runner_up=first_gap, first_radius_to_runner_up=first_radius)
    audit.stages.setdefault("local_rankings", []).append(row)
    for j, (response, p) in enumerate(responses[:2]):
        margin = alternatives[j]["robust_radius"]
        if rank in ("margin", "amplitude") and margin is not None and alternatives[j]["state_gain"] <= margin:
            row["margin_rejections"] = row.get("margin_rejections", 0) + 1
            continue
        result = audit.try_material(response.material, f"{stage}_{p.kind}", current=response.current)
        if result is None and audit.left > .05:
            result = audit.try_material(response.material, f"{stage}_{p.kind}_full_replay", initial=state.current)
        if _is_better(result, state, config):
            row["accepted_index"] = j
            return result
    return state


def _flow_velocity(audit, state, seed, gradient, time):
    width = (1.55 if audit.case.n <= 1600 else 2.) * (1. - time)
    speed = .95 if audit.case.n <= 1600 else .60
    v = projected_direction(audit, state, gradient, width, speed=speed)
    return v + .50 * (1. - time) * (seed.material - state.material)


def bridge(audit, state, seed, method, config):
    step, time, corrections = .50, 0., 0
    for j in range(config.epochs):
        if audit.left <= .02:
            break
        g0 = audit.gradient(state)
        if g0 is None:
            break
        v0 = _flow_velocity(audit, state, seed, g0, min(time / 3., 1.))
        h = step * (1. if time >= 3 else max(.35, 1. - .12*time))
        half = .5 if method == "b_euler" else 1.
        midpoint = audit.try_material(state.material + h * half * v0, f"{method}_first_{j}",
                                      initial=state.current)
        if midpoint is None:
            break
        g1 = audit.gradient(midpoint)
        if g1 is None:
            break
        v1 = _flow_velocity(audit, midpoint, seed, g1, min((time + h * half) / 3., 1.))
        target = (midpoint.material + .5*h*v1 if method == "b_euler" else
                  state.material + .5*h*(v0+v1))
        trial = audit.try_material(target, f"{method}_second_{j}", initial=midpoint.current)
        if _is_better(trial, state, config):
            state, time, corrections = trial, time + h, corrections + 1
        elif _is_better(midpoint, state, config):
            state, time = midpoint, time + half * h
        else:
            step *= .50
            if step < .04:
                break
    audit.stages["bridge"] = dict(method=method, time=float(time), accepted_correctors=corrections)


def frequency_carve(audit, state, bands, level, method, config):
    selected = bands[:-1] if len(bands) <= 3 else (bands[0], bands[-2])
    branches = []
    for case in selected:
        auxiliary = ExactTM(case, audit.budget_s)
        auxiliary.cpu_start, auxiliary.wall_start = audit.cpu_start, audit.wall_start
        branches.append(auxiliary)
    provenance = []
    for step, band in enumerate(branches + [audit]):
        if audit.left < .07:
            break
        state_on_band = (band.try_material(state.material, "frequency_state")
                         if band is not audit else state)
        threshold = audit.elapsed + audit.left / (len(branches) + 1 - step)
        attempts = 0
        while state_on_band is not None and audit.elapsed < threshold and attempts < 5:
            gradient = band.gradient(state_on_band)
            if gradient is None:
                break
            old = state_on_band
            if method == "c_frequency_unbound" or step == 0:
                state_on_band = _linear_repair(band, old, gradient, config, "frequency_smooth",
                                               sigma=1.3 if step == 0 else .65)
            else:
                phase = "boundary" if band is audit else "hole"
                state_on_band = geometric_step(band, old, gradient, level, config, phase, "linear",
                                                stage="frequency_" + phase)
                if state_on_band is old:
                    state_on_band = _linear_repair(band, old, gradient, config, "frequency_tail", sigma=.50)
            attempts += 1
            if state_on_band is old:
                break
        if band is not audit:
            if state_on_band is not None:
                tested = audit.try_material(state_on_band.material, f"frequency_original_gate_{step}",
                                            initial=state.current)
                if _is_better(tested, state, config):
                    state = tested
            audit.counts.update({f"aux_frequency_{step}_{k}": v for k, v in band.counts.items()})
            provenance.append(dict(k0=band.case.k0, attempts=attempts, rows=band.rows, solves=band.solves))
        elif state_on_band is not None:
            state = state_on_band
    audit.stages["frequencies"] = provenance


def run_carving(audit, seed, level, method, bands, config=CarvingConfig()):
    if method in ("b_euler", "b_heun"):
        return bridge(audit, seed, seed, method, config)
    if method in CROSS_BAND_METHODS and len(bands) > 1:
        return frequency_carve(audit, seed, bands, level, method, config)
    state = seed
    for epoch in range(config.epochs):
        if audit.left <= .02:
            break
        gradient = audit.gradient(state)
        if gradient is None:
            break
        next_state = state
        if method != "voxel":
            gradient_for_edit = gradient
            if method == "c_absorption" and epoch < 8:
                c = audit.case
                alpha = (2.5 / c.roi_L) * (1. - epoch / 8.)
                virtual = audit.damped_gradient(state, alpha)
                if virtual is not None:
                    gradient_for_edit = virtual
            phase = "hole" if epoch % 3 != 2 else "boundary"
            rank = {"d_block": "exact", "d_margin": "margin", "d_amplitude": "amplitude"}.get(method, "linear")
            if method in ("c_local", "c_absorption"):
                gradient_for_edit = ndimage.gaussian_filter(
                    gradient_for_edit.reshape(audit.case.shape), .75, mode="nearest").ravel()
            next_state = geometric_step(audit, state, gradient_for_edit, level, config, phase,
                                        rank, stage=f"{method}_{epoch}")
        if next_state is state or epoch % 3 == 2:
            gradient = gradient if next_state is state else audit.gradient(next_state)
            if gradient is not None:
                next_state = _linear_repair(audit, next_state, gradient, config,
                                            f"{method}_{epoch}_polish", sigma=.60)
        if next_state is state and epoch > 3:
            break
        state = next_state
    return state
