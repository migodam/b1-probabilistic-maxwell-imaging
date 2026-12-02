"""Real-linear port metrics for masked [frequency, receiver, source] arrays.

For a complex output cotangent u, this module uses the real pairing
Re(vdot(u, dy)). All transformations return complex128 pairs.
"""

from dataclasses import dataclass

import numpy as np


def _positive_eta(eta):
    eta = float(eta)
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be a positive, finite amplitude")
    return eta


def _normalize(z, eta):
    z = np.asarray(z, dtype=np.complex128)
    radius = np.hypot(np.abs(z), eta)
    return z / radius, radius


def _normalize_derivative(unit, radius, direction):
    return (direction - unit * np.real(unit.conj() * direction)) / radius


def q(a, b, eta):
    """C-infinity normalized edge product conj(a)*b/(s_a*s_b)."""
    eta = _positive_eta(eta)
    ua, _ = _normalize(a, eta)
    ub, _ = _normalize(b, eta)
    return ua.conj() * ub


def q_jvp(a, b, da, db, eta):
    """Real-linear directional derivative in the complex endpoint directions."""
    eta = _positive_eta(eta)
    ua, sa = _normalize(a, eta)
    ub, sb = _normalize(b, eta)
    dua = _normalize_derivative(ua, sa, da)
    dub = _normalize_derivative(ub, sb, db)
    return dua.conj() * ub + ua.conj() * dub


def q_vjp(a, b, cotangent, eta):
    """Endpoint cotangents for Re(vdot(cotangent, q_jvp(...)))."""
    eta = _positive_eta(eta)
    ua, sa = _normalize(a, eta)
    ub, sb = _normalize(b, eta)
    ga = _normalize_derivative(ua, sa, np.conj(cotangent) * ub)
    gb = _normalize_derivative(ub, sb, cotangent * ua)
    return ga, gb


def consecutive_links(physical_ids, *, periodic=False):
    """Build adjacency on the full declared acquisition order before masking."""
    ids = tuple(physical_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("acquisition order must have unique channel IDs")
    links = list(zip(ids[:-1], ids[1:], strict=True))
    if periodic and len(ids) > 2:
        links.append((ids[-1], ids[0]))
    return tuple(links)


@dataclass(frozen=True)
class EdgeSet:
    angular: np.ndarray
    frequency: np.ndarray

    @property
    def all(self):
        return np.concatenate((self.angular, self.frequency), axis=0)


def _id_maps(ids, nbands, nports):
    if ids is None:
        ids = np.arange(nports)
    ids = np.asarray(ids)
    if ids.shape == (nports,):
        ids = np.broadcast_to(ids, (nbands, nports))
    if ids.shape != (nbands, nports):
        raise ValueError("axis IDs must have shape [port] or [frequency, port]")
    maps = [{value: index for index, value in enumerate(row)} for row in ids]
    if any(len(mapping) != nports for mapping in maps):
        raise ValueError("physical axis IDs must be unique within a band")
    return maps


def _unique_links(links):
    links = tuple(links)
    pairs = [frozenset(pair) for pair in links]
    if any(len(pair) != 2 for pair in pairs) or len(set(pairs)) != len(pairs):
        raise ValueError("links require distinct endpoints and no duplicates")
    return links


def build_edges(mask, *, receiver_ids=None, source_ids=None, receiver_links=(),
                source_links=(), frequency_links=None):
    """Return valid angular and frequency neighbor pairs as flat C-order indices.

    Angular links are oriented pairs of physical axis IDs, declared from the
    unmasked acquisition. They hold the other angular axis fixed. An explicit
    list also works for a nonuniform arc or separate rings. Frequency links
    default to consecutive bands in the supplied acquisition order. Declare
    them explicitly when that array omits a band from the nominal order.
    Frequency links match the physical receiver AND source ID. IDs must
    distinguish geometrically distinct positions and polarization channels.
    """
    valid = np.asarray(mask, dtype=bool)
    if valid.ndim != 3:
        raise ValueError("mask must have shape [frequency, receiver, source]")
    nf, nr, ns = valid.shape
    rx = _id_maps(receiver_ids, nf, nr)
    tx = _id_maps(source_ids, nf, ns)
    receiver_links = _unique_links(receiver_links)
    source_links = _unique_links(source_links)
    if frequency_links is None:
        frequency_links = consecutive_links(range(nf))
    frequency_links = _unique_links(frequency_links)
    flat = np.arange(valid.size).reshape(valid.shape)
    angular = []
    frequency = []
    for f in range(nf):
        for left, right in receiver_links:
            if left in rx[f] and right in rx[f]:
                i, j = rx[f][left], rx[f][right]
                both = valid[f, i, :] & valid[f, j, :]
                angular.extend(zip(flat[f, i, both], flat[f, j, both], strict=True))
        for left, right in source_links:
            if left in tx[f] and right in tx[f]:
                i, j = tx[f][left], tx[f][right]
                both = valid[f, :, i] & valid[f, :, j]
                angular.extend(zip(flat[f, both, i], flat[f, both, j], strict=True))
    for f, g in frequency_links:
        if not (0 <= f < nf and 0 <= g < nf):
            raise ValueError("frequency links must index the supplied array")
        sources = [(tx[f][key], tx[g][key]) for key in tx[f].keys() & tx[g].keys()]
        if not sources:
            continue
        src_f, src_g = np.asarray(sorted(sources)).T
        for key in rx[f]:
            if key in rx[g]:
                i, j = rx[f][key], rx[g][key]
                both = valid[f, i, src_f] & valid[g, j, src_g]
                first = flat[f, i, src_f[both]]
                second = flat[g, j, src_g[both]]
                frequency.extend(zip(first, second, strict=True))
    return EdgeSet(np.asarray(angular, dtype=np.intp).reshape(-1, 2),
                   np.asarray(frequency, dtype=np.intp).reshape(-1, 2))


def _masked_observation(observed, mask):
    observed = np.asarray(observed, dtype=np.complex128)
    mask = np.array(mask, dtype=bool, copy=True)
    if observed.ndim != 3 or observed.shape != mask.shape or not mask.any():
        raise ValueError("observed and nonempty mask must have matching [F,R,S] shape")
    good = np.flatnonzero(mask.ravel())
    if not np.isfinite(observed.ravel()[good]).all():
        raise ValueError("observed entries must be finite within the mask")
    return observed, mask, good


def _prediction(prediction, shape):
    prediction = np.asarray(prediction, dtype=np.complex128)
    if prediction.shape != shape:
        raise ValueError("prediction shape differs from frozen observation shape")
    return prediction.ravel()


def _weight(weight, n):
    weight = float(weight)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("metric weights must be finite and nonnegative")
    return weight / max(n, 1)


class PhaseFlowMetric:
    """Half weighted mean-square Q edge and log-envelope residuals.

    Each included edge is counted once. Empty edge sets contribute zero.
    The log envelope is 0.5*log(|z|**2+eta**2) on each observed port.
    The output gradient is zero at every masked port.
    """

    def __init__(self, observed, mask, edges, eta, *, phase_weight=1.,
                 envelope_weight=1., angular_weight=None, frequency_weight=None):
        observed, mask, self.good = _masked_observation(observed, mask)
        self.shape = observed.shape
        self.eta = _positive_eta(eta)
        self.edges = edges
        self.edge_i, self.edge_j = edges.all.T
        if (np.any(self.edge_i < 0) or np.any(self.edge_j < 0)
                or np.any(self.edge_i >= mask.size) or np.any(self.edge_j >= mask.size)):
            raise ValueError("edge endpoint index is outside the observation")
        if not (np.all(mask.ravel()[self.edge_i]) and np.all(mask.ravel()[self.edge_j])):
            raise ValueError("both edge endpoints must be inside the observation mask")
        values = observed.ravel()
        self.q_observed = q(values[self.edge_i], values[self.edge_j], self.eta)
        _, obs_scale = _normalize(values[self.good], self.eta)
        self.envelope_observed = np.log(obs_scale)
        if angular_weight is None and frequency_weight is None:
            self.phase_factor = np.full(len(self.edge_i), _weight(phase_weight, len(self.edge_i)))
        else:
            na, nf = len(edges.angular), len(edges.frequency)
            wa = phase_weight if angular_weight is None else angular_weight
            wf = phase_weight if frequency_weight is None else frequency_weight
            self.phase_factor = np.repeat([_weight(wa, na), _weight(wf, nf)], [na, nf])
        self.envelope_factor = _weight(envelope_weight, len(self.good))
        self.phase_scale = np.sqrt(self.phase_factor)
        self.envelope_scale = np.sqrt(self.envelope_factor)

    def _pack(self, phase_residual, envelope_residual):
        phase_residual = self.phase_scale * phase_residual
        return np.concatenate((phase_residual.real, phase_residual.imag,
                               self.envelope_scale * envelope_residual))

    def residual(self, prediction):
        values = _prediction(prediction, self.shape)
        phase_residual = q(values[self.edge_i], values[self.edge_j], self.eta) - self.q_observed
        _, scale = _normalize(values[self.good], self.eta)
        return self._pack(phase_residual, np.log(scale) - self.envelope_observed)

    def residual_jvp(self, prediction, delta):
        values = _prediction(prediction, self.shape)
        direction = _prediction(delta, self.shape)
        phase = q_jvp(values[self.edge_i], values[self.edge_j],
                      direction[self.edge_i], direction[self.edge_j], self.eta)
        u, s = _normalize(values[self.good], self.eta)
        envelope = np.real(u.conj() * direction[self.good]) / s
        return self._pack(phase, envelope)

    def residual_vjp(self, prediction, cotangent):
        values = _prediction(prediction, self.shape)
        cotangent = np.asarray(cotangent, dtype=np.float64)
        n = len(self.edge_i)
        if cotangent.shape != (2 * n + len(self.good),):
            raise ValueError("residual cotangent shape differs from residual shape")
        phase = self.phase_scale * (cotangent[:n] + 1j * cotangent[n:2 * n])
        envelope = self.envelope_scale * cotangent[2 * n:]
        gradient = np.zeros_like(values)
        u, s = _normalize(values[self.good], self.eta)
        gradient[self.good] = envelope * u / s
        ga, gb = q_vjp(values[self.edge_i], values[self.edge_j], phase, self.eta)
        np.add.at(gradient, self.edge_i, ga)
        np.add.at(gradient, self.edge_j, gb)
        return gradient.reshape(self.shape)

    def loss_gradient(self, prediction):
        values = _prediction(prediction, self.shape)
        a, b = values[self.edge_i], values[self.edge_j]
        phase_residual = q(a, b, self.eta) - self.q_observed
        u, s = _normalize(values[self.good], self.eta)
        envelope_residual = np.log(s) - self.envelope_observed
        loss = .5 * (np.vdot(phase_residual, self.phase_factor * phase_residual).real
                     + self.envelope_factor * np.vdot(envelope_residual, envelope_residual).real)
        gradient = np.zeros_like(values)
        gradient[self.good] = self.envelope_factor * envelope_residual * u / s
        ga, gb = q_vjp(a, b, self.phase_factor * phase_residual, self.eta)
        np.add.at(gradient, self.edge_i, ga)
        np.add.at(gradient, self.edge_j, gb)
        return float(loss), gradient.reshape(self.shape)


class RytovMetric:
    """Direct principal-branch log-ratio objective with smoothed log amplitude.

    Pass a known empty/reference field in the same port ordering as the data.
    With scattered=True, both data and prediction are added to that field
    before taking the log ratio. Otherwise the arrays already contain total
    fields. The phase channel uses the actual principal branch of each ratio.
    The derivative is defined off the branch cut and total-field zeros.
    """

    def __init__(self, observed, mask, reference, eta, *, scattered=False,
                 phase_weight=1., envelope_weight=1.):
        observed, _, self.good = _masked_observation(observed, mask)
        self.shape = observed.shape
        self.eta = _positive_eta(eta)
        self.reference = np.asarray(np.broadcast_to(reference, self.shape).ravel()[self.good],
                                    dtype=np.complex128)
        if np.any(~np.isfinite(self.reference) | (self.reference == 0)):
            raise ValueError("Rytov reference must be finite and nonzero on observed ports")
        self.reference_unit = self.reference / abs(self.reference)
        self.scattered = scattered
        self.phase_factor = _weight(phase_weight, len(self.good))
        self.envelope_factor = _weight(envelope_weight, len(self.good))
        obs_total, _, self.envelope_observed, self.phase_observed = self._features(observed.ravel())
        if np.any(obs_total == 0):
            raise ValueError("direct principal Rytov is undefined on zero total observations")

    def _features(self, values):
        values = values[self.good]
        if self.scattered:
            values = values + self.reference
        u, s = _normalize(values, self.eta)
        reference_scale = np.hypot(abs(self.reference), self.eta)
        return values, u, np.log(s) - np.log(reference_scale), np.angle(
            values * self.reference_unit.conj())

    def _pack(self, phase, envelope):
        return np.concatenate((np.sqrt(self.phase_factor) * phase,
                               np.sqrt(self.envelope_factor) * envelope))

    def residual(self, prediction):
        values = _prediction(prediction, self.shape)
        total, _, envelope, phase = self._features(values)
        if np.any(total == 0):
            return np.full(2 * len(self.good), np.inf)
        return self._pack(phase - self.phase_observed, envelope - self.envelope_observed)

    def residual_jvp(self, prediction, delta):
        values = _prediction(prediction, self.shape)
        direction = _prediction(delta, self.shape)[self.good]
        total, unit, _, _ = self._features(values)
        phase = np.imag(direction / total)
        envelope = np.real(unit.conj() * direction) / np.hypot(abs(total), self.eta)
        return self._pack(phase, envelope)

    def loss_gradient(self, prediction):
        values = _prediction(prediction, self.shape)
        total, unit, envelope, phase = self._features(values)
        if np.any(total == 0):
            return np.inf, np.full(self.shape, np.nan, dtype=np.complex128)
        phase_residual = phase - self.phase_observed
        envelope_residual = envelope - self.envelope_observed
        loss = .5 * (self.phase_factor * np.vdot(phase_residual, phase_residual).real
                     + self.envelope_factor * np.vdot(envelope_residual, envelope_residual).real)
        gradient = np.zeros_like(values)
        gradient[self.good] = (
            1j * self.phase_factor * phase_residual / total.conj()
            + self.envelope_factor * envelope_residual * unit / np.hypot(abs(total), self.eta))
        return float(loss), gradient.reshape(self.shape)
