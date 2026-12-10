"""Full loaded waves and material tangents from three factorization paths."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import splu

from forward import VECTOR_GAIN
from network import z_to_s


NAIVE = "naive_per_code_vgf"
FIELD = "woodbury_block_vgf"
SCHUR = "port_maxwell_oc_reuse"
FUSED = "woodbury_fused_port_control"
ARMS = (NAIVE, FIELD, SCHUR, FUSED)


def vector_derivative(model, field):
    gain = getattr(model, "gain", VECTOR_GAIN)
    leading = field.shape[:-2]
    e = field.reshape(*leading, -1, 3, field.shape[-1])
    return (-gain * model.voxel * model._beta) * np.einsum("...mci,...mcj->...ijm", e, e)


def sparse_material(model, material):
    layout = material.reshape(model.shape)
    expanded = layout.repeat(model._ratio, axis=0).repeat(model._ratio, axis=1)
    eta = np.full((model.field_n, model.field_n), 1 / model.eps_b)
    eta[model._lo:model._hi, model._lo:model._hi] = 1 / (model.eps_b + expanded)
    return model._operator(eta, model.k), eta


def dense_field(green, polarization, source):
    # The prescribed development profiles are positive in the full ROI.
    # The state on every material cell is the returned LU solution itself.
    operator = np.multiply(green, -polarization, order="F")
    operator.flat[::len(green) + 1] += 1
    return solve(operator, source, assume_a="gen", overwrite_a=True, check_finite=False)


@dataclass(frozen=True)
class SparseCodes:
    top_right: object
    bottom_left: object
    bottom_right: tuple
    rhs: np.ndarray
    feed_aa: np.ndarray
    feed_ap: np.ndarray
    readout: np.ndarray


def prepare_sparse_codes(model, active, hidden, zload):
    """Fixed CSC couplings for the parent's independent augmented TE solve."""
    feed = model._feed
    return SparseCodes(
        top_right=csc_matrix(-model._rhs[:, hidden]),
        bottom_left=csc_matrix(model._readout[hidden]),
        bottom_right=tuple(csc_matrix(feed[np.ix_(hidden, hidden)] + diag) for diag in zload),
        rhs=np.vstack((model._rhs[:, active], -feed[np.ix_(hidden, active)])),
        feed_aa=feed[np.ix_(active, active)], feed_ap=feed[np.ix_(active, hidden)],
        readout=model._readout[active],
    )


def naive_sparse(model, material, code):
    base, eta = sparse_material(model, material)
    size = len(model._mass)
    na = code.rhs.shape[1]
    waves, tangents = [], []
    for bottom_right in code.bottom_right:
        operator = bmat(((base, code.top_right), (code.bottom_left, bottom_right)), format="csc")
        states = splu(operator).solve(code.rhs)
        h, passive = states[:size], states[size:]
        z = code.feed_aa + code.readout @ h + code.feed_ap @ passive
        wave, tangent = z_to_s(z, model._derivative(h, na, eta))
        waves.append(wave)
        tangents.append(tangent)
    return np.stack(waves), np.stack(tangents)


def naive_dense(model, material, prepared):
    """Historical compiled Green and drive, with no redundant full-support propagation."""
    polarization = model._beta * np.repeat(material.ravel(), 3)
    waves, tangents = [], []
    for green, source, bare, feedback in prepared:
        field = dense_field(green, polarization, source)
        current = polarization[:, None] * field
        waves.append(bare + feedback @ current)
        # Fields solve excitations of 2 a. From Cayley, dS is one half the
        # power-wave field derivative in the original current-work convention.
        tangents.append(.5 * vector_derivative(model, field))
    return np.stack(waves), np.stack(tangents)


def open_state(model, material, sparse):
    """Solve for all N open-current excitations through one volume factorization."""
    if sparse:
        operator, aux = sparse_material(model, material)
        field = splu(operator).solve(model._rhs)
        z = model._feed + model._readout @ field
    else:
        polarization = model._beta * np.repeat(material.ravel(), 3)
        field = dense_field(model._g, polarization, model._b)
        z = model._feed + model._c @ (polarization[:, None] * field)
        aux = None
    return z, field, aux


@dataclass(frozen=True)
class PortLoads:
    active: np.ndarray
    hidden: np.ndarray
    passive_diagonal: np.ndarray
    full_diagonal: np.ndarray
    source: np.ndarray
    identity_active: np.ndarray


def prepare_ports(active, hidden, terms):
    count, nh = terms.shape
    na = len(active)
    size = na + nh
    passive = terms[..., None] * np.eye(nh)
    full = np.zeros((count, size, size), complex)
    full[:, active, active] = 1
    full[:, hidden, hidden] = terms
    return PortLoads(active, hidden, passive, full, np.eye(size)[:, active], np.eye(na))


def block_current(z, ports):
    """Block-LU Woodbury result: half the loaded currents for unit incident waves."""
    system = z + ports.full_diagonal
    source = np.broadcast_to(ports.source, (len(system), *ports.source.shape))
    current = np.linalg.solve(system, source)
    return ports.identity_active - 2 * current[:, ports.active], current


def schur_current(z, ports):
    """Parent impedance Schur extension, using the same half-current convention."""
    a, b = ports.active, ports.hidden
    count = len(ports.passive_diagonal)
    ba = z[np.ix_(b, a)]
    bb = z[np.ix_(b, b)] + ports.passive_diagonal
    passive = -np.linalg.solve(bb, np.broadcast_to(ba, (count, *ba.shape)))
    aa = z[np.ix_(a, a)] + z[np.ix_(a, b)] @ passive
    y = np.linalg.solve(aa + ports.identity_active, np.broadcast_to(ports.identity_active, aa.shape))
    q = np.empty((len(y), len(z), len(a)), complex)
    q[:, a] = y
    q[:, b] = passive @ y
    return ports.identity_active - 2 * y, q


def woodbury_fields(model, material, ports, sparse):
    z, open_fields, eta = open_state(model, material, sparse)
    wave, q = block_current(z, ports)
    # Build each physical loaded field before taking local work products.
    # One BLAS call moves all K batches back to the volume, each with p RHS.
    count, size, na = q.shape
    loaded = (open_fields @ q.transpose(1, 0, 2).reshape(size, -1)).reshape(-1, count, na).transpose(1, 0, 2)
    if sparse:
        tangent = np.stack([model._derivative(field, na, eta) for field in loaded])
    else:
        tangent = vector_derivative(model, loaded)
    return wave, 2 * tangent


def contract_ports(open_derivative, current):
    """Evaluate the transpose congruence for all K patterns and all material variables."""
    count, size, na = current.shape
    variables = open_derivative.shape[-1]
    first = current.transpose(0, 2, 1).reshape(-1, size) @ open_derivative.reshape(size, -1)
    first = first.reshape(count, na, size, variables).transpose(0, 3, 1, 2)
    return 2 * (first @ current[:, None]).transpose(0, 2, 3, 1)


def port_derivatives(model, material, ports, sparse, current_map):
    z, open_fields, eta = open_state(model, material, sparse)
    open_derivative = (model._derivative(open_fields, len(z), eta) if sparse
                       else vector_derivative(model, open_fields))
    wave, current = current_map(z, ports)
    return wave, contract_ports(open_derivative, current)


def model_dimensions(model, active, sparse):
    n = len(model._mass) if sparse else model._b.shape[0]
    return {"full_material_volume_dimension": n, "full_ports": model.ports, "active_ports": len(active),
            "hidden_ports": model.ports - len(active), "material_variables": int(np.prod(model.shape))}


def per_arm_work(dim, count, sparse):
    n, p, h, m = (dim[x] for x in ("full_material_volume_dimension", "active_ports", "hidden_ports", "material_variables"))
    return {
        NAIVE: {"volume_factorizations": count, "volume_rhs": count * p, "factored_volume_dim": n + h if sparse else n,
                "per_code_port_factor_sizes": [p] if sparse else [], "volume_refill_rhs": 0,
                "local_tangent_pairs_per_cell": count * p**2, "port_tangent_congruence_count": 0},
        FIELD: {"volume_factorizations": 1, "volume_rhs": p + h, "factored_volume_dim": n,
                "per_code_port_factor_sizes": [p + h], "volume_refill_rhs": count * p,
                "local_tangent_pairs_per_cell": count * p**2, "port_tangent_congruence_count": 0},
        SCHUR: {"volume_factorizations": 1, "volume_rhs": p + h, "factored_volume_dim": n,
                "per_code_port_factor_sizes": [h, p], "volume_refill_rhs": 0,
                "local_tangent_pairs_per_cell": (p + h)**2, "port_tangent_congruence_count": count * m},
        FUSED: {"volume_factorizations": 1, "volume_rhs": p + h, "factored_volume_dim": n,
                "per_code_port_factor_sizes": [p + h], "volume_refill_rhs": 0,
                "local_tangent_pairs_per_cell": (p + h)**2, "port_tangent_congruence_count": count * m},
    }
