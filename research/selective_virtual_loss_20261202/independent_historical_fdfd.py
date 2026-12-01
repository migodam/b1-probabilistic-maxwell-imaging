"""Direct full-grid FDFD replay of LD26 at 3 GHz, using only frozen archives."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy import constants, sparse
from scipy.sparse.linalg import splu


def replay_operators(xy, angles, rx_xy, step, alpha, frequency):
    q0 = frequency * (2 * np.pi / constants.c)
    k = q0 + 1j * alpha
    axis = np.unique(xy[:, 0])
    n = axis.size
    np.testing.assert_array_equal(np.unique(xy[:, 1]), axis)
    edge = .295
    width = axis.max() + step - edge
    pml = -2 * np.log(1e-7) / width

    def jacobian(x):
        return 1 + 1j * (pml / k) * (np.maximum(0, abs(x) - edge) / width)**3

    # Insert every physical row connection independently, including boundary flux
    # into zero-valued ghost nodes. The second stencil has stride 2.
    ids = np.arange(n)
    row, col, val = [], [], []
    for stride, extrapolation in ((1, 4 / 3), (2, -1 / 3)):
        for direction in (-1, 1):
            neighbor = ids + direction * stride
            flux = extrapolation / ((stride * step)**2 * jacobian(axis + direction * step * stride / 2))
            legal = (0 <= neighbor) & (neighbor < n)
            row += [ids, ids[legal]]
            col += [ids, neighbor[legal]]
            val += [flux, -flux[legal]]
    axial = sparse.coo_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(n, n))
    stretch = jacobian(axis)
    diagonal = sparse.diags_array(stretch, offsets=0)
    k2_mass = k**2 * np.outer(stretch, stretch).ravel()
    matrix = (sparse.kron(diagonal, axial) + sparse.kron(axial, diagonal) -
              sparse.diags_array(k2_mass, offsets=0)).tocsc()
    direction = np.array([np.cos(angles), np.sin(angles)])
    incident = np.exp(1j * q0 * (xy @ direction))
    xy_at_recv = (rx_xy - axis[0]) / step
    raw = np.floor(xy_at_recv).astype(int)
    dx, dy = (xy_at_recv - raw).T
    grid = raw[:, 1] * n + raw[:, 0]
    ports = sparse.coo_matrix(
        (np.column_stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy)).ravel(),
         (np.repeat(np.arange(len(rx_xy)), 4), (grid[:, None] + [0, 1, n, n + 1]).ravel())),
        shape=(len(rx_xy), n**2),
    ).tocsr()
    return matrix, k2_mass, incident, ports


def simulate(q, ops, scale, directions=()):
    matrix, k2_mass, incident, port = ops
    perturbation = k2_mass * q
    factored = splu((matrix - sparse.diags_array(perturbation, offsets=0)).tocsc())
    scattered = factored.solve(perturbation[:, None] * incident)
    total = incident + scattered
    derivatives = np.array([scale * (port @ factored.solve((k2_mass * tangent)[:, None] * total))
                            for tangent in directions])
    return scale * (port @ scattered), derivatives


def observed_at(archive, receiver_indices, sources):
    return archive[-1][np.ix_(receiver_indices, sources)]


def vectorize(z):
    flat = z.ravel()
    return np.concatenate((flat.real, flat.imag))


def probe(p, directions, ops, weights, amplitude, sigma):
    prediction, differential = simulate(p, ops, amplitude, directions=directions)
    strong_alternatives = np.stack([vectorize(v) for v in differential[:2]], axis=1)
    weak = vectorize(differential[2])
    conditional = weak - strong_alternatives @ np.linalg.lstsq(strong_alternatives, weak, rcond=None)[0]
    removed = simulate(p - .85 * weights[1], ops, amplitude)[0]
    return prediction, {
        "conditional_weak_tangent_per_noise_rms": float(np.linalg.norm(conditional) / (sigma * np.sqrt(prediction.size))),
        "real_weak_toggle_rms_over_noise": float(np.linalg.norm(prediction - removed) / (sigma * np.sqrt(prediction.size))),
    }


def replay(parent):
    start = process_time()
    meta = json.loads((parent / "acquisition.json").read_text())
    frequency = 3e9
    k0 = (2 * np.pi * frequency) / constants.c
    impedance = 2 * np.pi * frequency * 8.8541878128e-12
    angles, rx = (np.asarray(meta[key]) for key in ("source_angles_rad", "receiver_xy_m"))
    amplitude, sigma = (meta[key] for key in ("applied_amplitude", "noise_complex_rms"))
    tx_train, rx_train = (meta[key] for key in ("train_source_indices", "train_receiver_indices"))
    mode_gain = np.array([6.25, .85])
    loss_mix = np.array([1, .2])
    entries = []
    for name, condition, conductivity, full_space in (
        ("closed_shell", "A", 0., False),
        ("closed_shell", "B_low", .03, False),
        ("open_cavity", "B_high", .60, False),
        ("open_cavity", "B_high", .60, True),
    ):
        alpha = k0 * np.sqrt(7.25 + 1j * conductivity / impedance).imag / np.sqrt(7.25) if full_space else 0.
        with np.load(parent / f"observations/{name}_geometry.npz") as geometry:
            xy, weights = (geometry[key] for key in ("xy", "frac"))
        operators = replay_operators(xy, angles[tx_train], rx[rx_train], meta["primary_h_m"], alpha, frequency)
        tangent = np.array([mode_gain[0] * weights[0], 1j * weights[0] * .15 / impedance, mode_gain[1] * weights[1]])
        loss = np.zeros(weights.shape[1]) if full_space else conductivity * (loss_mix @ weights) / impedance
        truth = mode_gain @ weights + 1j * loss
        prediction, values = probe(truth, tangent, operators, weights, amplitude, sigma)
        stem = f"{name}_{'virtual_' if full_space else ''}{condition}"
        with np.load(parent / f"basins/{stem}.npz") as surface:
            grid_a, grid_b = (surface[key] for key in ("strong_axis", "weak_axis"))
            i, j = np.unravel_index(np.argmin(surface["obj"][-1]), surface["obj"][-1].shape)
            location = np.array([grid_a[i], grid_b[j]])
            reported_grid = surface["obj"][-1, i, j]
            if full_space:
                clean, measured = (surface[key][-1] for key in ("virtual_clean", "virtual_data"))
        if not full_space:
            with np.load(parent / f"observations/ld26_{name}__{condition}__primary.npz") as record:
                clean, measured = (observed_at(record[key], rx_train, tx_train) for key in ("clean", "observed"))
        at_minimum = simulate((location * mode_gain) @ weights + 1j * loss, operators, amplitude)[0]
        misfit = np.mean(abs(at_minimum - measured)**2) / meta["reference_rms"]**2
        residual = np.linalg.norm(prediction - clean) / np.linalg.norm(clean)
        assert residual < 1e-9
        np.testing.assert_allclose(misfit, reported_grid, atol=1e-10)
        reported = json.loads((parent / f"basins/{stem}.json").read_text())["probes"]["freq"][-1]
        np.testing.assert_allclose(values["conditional_weak_tangent_per_noise_rms"],
                                   reported["weak_conditional_rms_over_noise"], rtol=1e-8)
        np.testing.assert_allclose(values["real_weak_toggle_rms_over_noise"],
                                   reported["weak_real_rms_over_noise"], rtol=1e-8)
        entries.append({"name": stem, "alpha_np_m": float(alpha),
                        "port_closure_relative_error": float(residual), "known_argmin": location.tolist(),
                        "known_argmin_sse": float(misfit), **values})
    ratio = entries[1]["conditional_weak_tangent_per_noise_rms"] / entries[0]["conditional_weak_tangent_per_noise_rms"]
    return {"checks": entries, "closed_shell_weak_conditional_relative_retention": ratio,
            "offline_cpu_seconds": process_time() - start}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent-archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(replay(args.parent_archive), indent=2) + "\n")
