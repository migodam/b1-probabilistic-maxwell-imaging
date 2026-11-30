"""Ragged-receiver form of the bundle's released_nosource_dual_global arm."""

import numpy as np
from scipy import linalg
from scipy.fft import fftn, ifftn


class FourierSpan:
    """Orthogonal projector onto per-source spans of Fourier modes and V_s."""

    def __init__(self, shape, mf, groups, costs):
        self.shape = shape
        self.costs = costs
        axes = [np.unique(np.r_[np.arange(mf), np.arange(n - mf, n)]) for n in shape]
        self.mask = np.zeros(shape, bool)
        self.mask[np.ix_(*axes)] = True
        self.groups = []
        for columns, visible in groups:
            scale = max(linalg.norm(visible, 2), 1.)
            missing = visible - self.fourier(visible)
            u, singular_values, _ = linalg.svd(missing, full_matrices=False, check_finite=False)
            basis = u[:, singular_values > 1e-11 * scale]
            costs["Fourier_complement_SVD"] += 1
            self.groups.append((columns, basis))

    def fourier(self, current):
        self.costs["Fourier_projector_calls"] += 1
        self.costs["Fourier_projector_RHS"] += current.shape[1]
        spectrum = fftn(current.reshape(self.shape + (-1,)), axes=(0, 1), norm="ortho")
        spectrum[~self.mask] = 0
        return ifftn(spectrum, axes=(0, 1), norm="ortho").reshape(current.shape)

    def __call__(self, current):
        projected = self.fourier(current)
        for columns, basis in self.groups:
            projected[:, columns] += basis @ (basis.conj().T @ current[:, columns])
        return projected


def visible_setup(model, y, rank, rank_rtol=None):
    costs = model.clock.counts
    groups = {}
    for source, indices in enumerate(model.ports.indices(model.ns)):
        groups.setdefault(tuple(indices), []).append(source)
    current = np.zeros_like(model.E)
    bases, spectra = [], []
    for receivers, columns in groups.items():
        model.clock.check()
        columns = np.asarray(columns)
        receiver = model.ports.S[np.asarray(receivers)]
        left, singular_values, right = linalg.svd(receiver, full_matrices=False, check_finite=False)
        costs["receiver_SVD"] += 1
        retained = min(rank, len(singular_values))
        if rank_rtol is not None:
            retained = int(np.sum(singular_values >= rank_rtol * singular_values[0]))
        visible = right[:retained].conj().T
        if model.ports.valid_mask is None:
            observed = y[:, columns]
        else:
            observed = np.column_stack([y[model.ports.valid_mask[:, s], s] for s in columns])
        current[:, columns] = visible @ (
            (left[:, :retained].conj().T @ observed) / singular_values[:retained, None]
        )
        bases.append((columns, visible))
        spectra.append(dict(columns=columns.tolist(), rank=retained,
                            singular_values=singular_values.tolist()))
    return current, bases, spectra


def soft_visible(model, y, initial, *, modes=(6, 10, 16), betas=(6., 2., .5),
                 rank=5, max_per_stage=500, beta_current=None, rank_rtol=None,
                 telemetry=None, current_hook=None):
    """Yield (material, step, stage, is_stage_end), with the legacy PaperModel API.

    Use padded compact Y with invalid entries zero and the corresponding original
    receiver indices and boolean valid_mask in PaperModel. For shared receivers,
    Y's rows are in S order. Zero-based stage and one-based step. Every update
    uses the original full-current global PR as in experiment/one_mechanism.py.
    Max updates are fixed by stage, while model.clock.check enforces runtime.
    Optional current_hook(step, stage, J, Q, delta2) receives each finished step.
    """
    from research.research_max_struct_r2.src.cie_global import _baseline_readout

    telemetry = {} if telemetry is None else telemetry
    start, bases, spectra = visible_setup(model, y, rank, rank_rtol)
    telemetry["receiver_spectra"] = spectra
    telemetry["stages"] = []
    material = initial.copy()
    weights_data = 1 / np.maximum(np.sum(abs(y) ** 2, axis=0), 1e-300)
    weights_state = 1 / np.maximum(np.sum(abs(model.E) ** 2, axis=0), 1e-300)
    regularizer = lambda x: model.reg.evaluate(x)[:2]
    cost = model.clock.counts
    cfg = {"cache_material_value_gradient": True}
    bounds = (np.zeros(model.n), np.full(model.n, 20.))
    beta = betas[0] if beta_current is None else beta_current

    step = 0
    current = start.copy()
    for stage, (mf, bm) in enumerate(zip(modes, betas, strict=True)):
        model.clock.check()
        projector = FourierSpan(model.shape, mf, bases, cost)
        current = projector(current)
        field = model.E + model.green.apply(current)
        telemetry["stages"].append(dict(stage=stage, mf=mf, beta_current=beta,
                                        beta_material=bm, cpu=model.clock.cpu(),
                                        wall=model.clock.wall()))
        old_gradient = old_direction = None
        for iteration in range(max_per_stage):
            model.clock.check()
            p = (beta / (1 + beta * material))[:, None]
            residual_data = model.ports.receive(current) - y
            weighted_state = p * (p * (current - material[:, None] * field) * weights_state)
            raw = model.ports.adjoint(residual_data * weights_data)
            raw += weighted_state - model.green.adjoint(material[:, None] * weighted_state)
            gradient = projector(raw)
            direction = -gradient
            if old_gradient is not None:
                pr = max(0., np.sum((gradient.conj() * (gradient - old_gradient)).real)
                         / max(np.sum(abs(old_gradient) ** 2), 1e-300))
                direction += pr * old_direction
                if np.sum((gradient.conj() * direction).real) >= 0:
                    direction = -gradient
            d_field = model.green.apply(direction)
            d_data = model.ports.receive(direction)
            d_state = p * (direction - material[:, None] * d_field)
            denom = np.sum(weights_data * np.sum(abs(d_data) ** 2, axis=0)
                           + weights_state * np.sum(abs(d_state) ** 2, axis=0))
            alpha = -np.sum((gradient.conj() * direction).real) / max(denom, 1e-300)
            change = alpha * direction
            delta2 = np.sum(abs(change) ** 2) / max(np.sum(abs(current) ** 2), 1e-300)
            current += change
            field += alpha * d_field
            material, _ = _baseline_readout(current, field, material, bm, weights_state,
                                            1., bounds, regularizer, True, cfg, cost)
            old_gradient, old_direction = gradient, direction
            step += 1
            cost["PR_CG_steps"] += 1
            if current_hook is not None:
                current_hook(step, stage, current, field, delta2)
            model.clock.check()
            yield material, step, stage, iteration + 1 == max_per_stage
