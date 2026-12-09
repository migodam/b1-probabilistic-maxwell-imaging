"""50-ohm power waves, independent launches and terminated test-set pairs."""

from itertools import combinations
from pathlib import Path

import numpy as np
import skrf as rf

Z0 = 50.0


def inspect_frequency(frequency, path):
    if (len(frequency) < 1 or not np.isfinite(frequency).all()
            or frequency[0] <= 0 or np.any(np.diff(frequency) <= 0)):
        raise ValueError(f"{path}: frequencies must be positive and strictly increasing")


def same_grid(got, expected, path):
    if got.shape != expected.shape or not np.allclose(got, expected, rtol=0, atol=1e-3):
        raise ValueError(f"{path}: frequency grid differs (resweep to the frozen grid)")


def read_s(path, count=None, frequency=None):
    path = Path(path)
    network = rf.Network(str(path))
    f = network.f
    inspect_frequency(f, path)
    if frequency is not None:
        same_grid(f, frequency, path)
    if count is not None and network.nports != count:
        raise ValueError(f"{path}: expected {count} ports, found {network.nports}")
    if (not np.isfinite(network.z0).all() or np.any(network.z0.real <= 0)
            or np.any(abs(network.z0.imag) > 1e-10)):
        raise ValueError(f"{path}: real positive reference impedances required")
    if not np.allclose(network.z0, Z0, atol=1e-10, rtol=0):
        network.renormalize(Z0, s_def="power")
    if not np.isfinite(network.s).all():
        raise ValueError(f"{path}: nonfinite S")
    return f, network.s


def write_s(path, frequency, s):
    path = Path(path)
    if path.suffix.lower() != f".s{s.shape[-1]}p":
        raise ValueError(f"{path}: extension does not match port count")
    path.parent.mkdir(parents=True, exist_ok=True)
    network = rf.Network(frequency=rf.Frequency.from_f(frequency, unit="hz"), s=s, z0=Z0)
    network.write_touchstone(filename=str(path), form="ri", skrf_comment=False)


def sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def solve_checked(a, b, description):
    singular = np.linalg.svd(a, compute_uv=False)
    if np.any(singular[..., -1] <= 1e-11 * np.maximum(1.0, singular[..., 0])):
        raise ValueError(f"{description}: ill-conditioned conversion at one or more frequencies")
    return np.linalg.solve(a, b)


def s_to_y(s):
    eye = np.eye(s.shape[-1])
    return solve_checked(eye + s, eye - s, "S→Y (check I+S)")


def y_to_s(y):
    eye = np.eye(y.shape[-1])
    return solve_checked(eye + y, eye - y, "Y→S (check I+Y)")


def blocks(network):
    n = network.shape[-1] // 2
    return network[..., :n, :n], network[..., :n, n:], network[..., n:, :n], network[..., n:, n:]


def cascade_s(fixture, load):
    """Terminate the second half of a coupled fixture with 'load' S."""
    a, b, c, d = blocks(fixture)
    eye = np.eye(load.shape[-1])
    return a + b @ load @ solve_checked(eye - d @ load, c, "cascade")


def deembed_s(fixture, measured):
    a, b, c, d = blocks(fixture)
    eye = np.eye(measured.shape[-1])
    right = solve_checked(c.swapaxes(-1, -2), (measured - a).swapaxes(-1, -2), "fixture forward")
    x = solve_checked(b, right.swapaxes(-1, -2), "fixture reverse")
    return solve_checked(eye + x @ d, x, "de-embedding")


def uncoupled_fixture(launches):
    """Collect measured s2p launches (1 outer, 2 inner); one launch per port."""
    n = len(launches)
    fixture = np.zeros((len(launches[0]), 2*n, 2*n), complex)
    for port, launch in enumerate(launches):
        for i in range(2):
            for j in range(2):
                fixture[:, port + i*n, port + j*n] = launch[:, i, j]
    return fixture


def termination_adapters(gamma):
    """Lossless port adapters whose matched inner reflection is gamma."""
    if np.any(abs(gamma) >= 1):
        raise ValueError("Pair reconstruction needs passive, partially matched terminations")
    t = np.sqrt(1 - abs(gamma)**2)
    adapters = np.empty((*gamma.shape, 2, 2), complex)
    adapters[..., 0, 0], adapters[..., 1, 1] = -gamma.conj(), gamma
    adapters[..., 0, 1] = adapters[..., 1, 0] = t
    return adapters


def read_network(spec, directory, n, frequency=None):
    """Read an n-port file or reconstruct from pair files with other ports matched."""
    if isinstance(spec, str):
        return (*read_s(directory / spec, n, frequency), {})
    if not isinstance(spec, dict) or "pairs" not in spec:
        raise ValueError("A network spec must be a Touchstone path or a pairs table")
    pairs = {}
    for i, j, name in spec["pairs"]:
        key = (i - 1, j - 1)
        if not 0 <= key[0] < key[1] < n or key in pairs:
            raise ValueError(f"Invalid or duplicate pair {i},{j}")
        f, pairs[key] = read_s(directory / name, 2, frequency)
        frequency = f
    if set(pairs) != set(combinations(range(n), 2)):
        raise ValueError(f"All {n * (n - 1) // 2} distinct pairs are required")
    adapters = None
    if "terminations" in spec:
        if len(spec["terminations"]) != n:
            raise ValueError("Provide one measured s1p termination at each physical port")
        gamma = np.stack([read_s(directory / name, 1, frequency)[1][:, 0, 0]
                          for name in spec["terminations"]])
        adapters = termination_adapters(gamma)
        for (i, j), s in pairs.items():
            pairs[i, j] = cascade_s(uncoupled_fixture(adapters[[i, j]]), s)
    result = np.empty((len(frequency), n, n), complex)
    diag = [[] for _ in range(n)]
    for (i, j), s in pairs.items():
        diag[i].append(s[:, 0, 0])
        diag[j].append(s[:, 1, 1])
        result[:, i, j], result[:, j, i] = s[:, 0, 1], s[:, 1, 0]
    differences = []
    for i, values in enumerate(diag):
        result[:, i, i] = np.mean(values, axis=0)
        differences.extend(
            np.abs(x - y).max() for x, y in combinations(values, 2)
        )
    max_spread = float(max(differences, default=0))
    budget = float(spec.get("max_diag_spread", 0.002))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Pair repeat budget must be positive and finite")
    if max_spread > budget:
        raise ValueError(f"Pairwise diagonal spread {max_spread:g} exceeds {budget:g}")
    stats = {"max_pair_diagonal_spread": max_spread,
             "pair_termination_correction": adapters is not None}
    if adapters is not None:
        result = deembed_s(uncoupled_fixture(adapters), result)
        stats["max_raw_termination_reflection"] = float(abs(gamma).max())
    return frequency, result, stats
