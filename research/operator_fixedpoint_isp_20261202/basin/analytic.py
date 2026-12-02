"""Continuum slab and concentric cylindrical references with Green collocation."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.special import jv, jvp, yv, yvp, hankel1, h1vp

from methods import Green


@dataclass
class Case:
    name: str
    op: Green
    truth: np.ndarray
    volume: np.ndarray
    reference: object
    cylinder_tail_relative: float | None = None


def gauss(lo, hi, nodes, weight):
    return .5 * ((hi - lo) * nodes + hi + lo), .5 * (hi - lo) * weight


def collocation(edges, size, radial):
    nodes, weights = np.polynomial.legendre.leggauss(size)
    intervals = list(zip(edges[:-1], edges[1:]))
    groups = [gauss(left, right, nodes, weights) for left, right in intervals]
    x = np.concatenate([coords for coords, _ in groups])
    w = np.concatenate([rule for _, rule in groups])
    if radial:
        w = w * x
    segments = []
    for sample in x:
        matching = []
        for (left, right), (local_x, _) in zip(intervals, groups):
            breaks = [left, sample, right] if left < sample < right else [left, right]
            all_x, all_w = zip(*(gauss(a, b, nodes, weights)
                                 for a, b in zip(breaks[:-1], breaks[1:])))
            source = np.concatenate(all_x)
            quad = np.concatenate(all_w)
            if radial:
                quad = quad * source
            interp = BarycentricInterpolator(local_x, np.eye(size), rng=0)(source)
            matching.append((source, quad[:, None] * interp))
        segments.append(matching)
    return x, w, segments


def internal_green(x, segments, kernel):
    return np.array([np.concatenate([kernel(sample, src) @ quad
                                     for src, quad in per_row])
                     for sample, per_row in zip(x, segments)])


def slab_reference(point, k, transverse, edges):
    output = []
    for sin_theta in transverse:
        kk = k * np.sqrt(1 - sin_theta**2)
        prop = np.eye(2, dtype=complex)
        for q, width in zip(point, np.diff(edges)):
            kn = k * np.sqrt(1 + q - sin_theta**2)
            phi = kn * width
            mat = np.array([[np.cos(phi), np.sin(phi) / kn],
                            [-kn * np.sin(phi), np.cos(phi)]])
            prop = mat @ prop
        left_p = np.array([1, 1j * kk])
        left_m = left_p.conj()
        right_p = left_p * np.exp(1j * kk * edges[-1])
        right_m = left_m * np.exp(-1j * kk * edges[-1])
        lhs = np.column_stack((prop @ left_m, -right_p))
        rhs = np.column_stack((-prop @ left_p, right_m))
        totals = np.linalg.solve(lhs, rhs)
        output.append(totals - np.array([[0, 1], [1, 0]]))
    return np.array(output)


def slab(size=20):
    k = 2 * np.pi
    transverse = [0., .40, .68]
    edges = np.array([0., .73, 1.21])
    x, w, segments = collocation(edges, size, radial=False)
    weight = np.sqrt(w)
    green, receive, incident = [], [], []
    for sin_theta in transverse:
        kk = k * np.sqrt(1 - sin_theta**2)
        strength = 1j * k**2 / (2 * kk)
        g = internal_green(x, segments, lambda a, b: strength * np.exp(1j * kk * abs(a - b)))
        direction = np.exp(1j * kk * x)
        green.append(g * weight[:, None] / weight)
        receive.append(strength * np.stack((direction, direction.conj())) * weight)
        incident.append(np.stack((direction, direction.conj()), axis=-1) * weight[:, None])
    labels = np.tile(np.repeat(np.arange(2), size), (len(transverse), 1))
    op = Green(np.array(green), np.array(receive), np.array(incident), labels,
               np.array([10., 10.]))
    return Case("cfp0_slab__k2pi_p3_sides_both_full", op, np.array([3.2, 6.1]),
                np.diff(edges), lambda point: slab_reference(point, k, transverse, edges))


def cylinder_reference(point, k, edges, read_radius, orders):
    samples = []
    for order in orders:
        ka, kb = k * np.sqrt(1 + point)
        ri, ro = edges[1:]
        system = np.array([
            [jv(order, ka * ri), -jv(order, kb * ri), -yv(order, kb * ri), 0],
            [ka * jvp(order, ka * ri), -kb * jvp(order, kb * ri),
             -kb * yvp(order, kb * ri), 0],
            [0, jv(order, kb * ro), yv(order, kb * ro), -hankel1(order, k * ro)],
            [0, kb * jvp(order, kb * ro), kb * yvp(order, kb * ro), -k * h1vp(order, k * ro)],
        ], dtype=complex)
        rhs = np.array([0, 0, jv(order, k * ro), k * jvp(order, k * ro)])
        coefficient = np.linalg.solve(system, rhs)[-1]
        samples.append(coefficient * hankel1(order, k * read_radius)
                       * np.sqrt(2 if order else 1))
    return np.array(samples)[:, None, None]


def cylinder(size=20):
    k, read_radius, orders = 2 * np.pi, 1.42, np.arange(15)
    edges = np.array([0., .42, .70])
    truth = np.array([5., 8.])
    x, w, segments = collocation(edges, size, radial=True)
    weight = np.sqrt(w)
    green, receive, incident = [], [], []
    strength = .5j * np.pi * k**2
    for order in orders:
        def kernel(sample, src):
            return strength * jv(order, k * np.minimum(sample, src)) * hankel1(
                order, k * np.maximum(sample, src))
        g = internal_green(x, segments, kernel)
        mode = jv(order, k * x)
        green.append(g * weight[:, None] / weight)
        receive.append((strength * mode * hankel1(order, k * read_radius) * weight)[None])
        incident.append((mode * weight * np.sqrt(2 if order else 1))[:, None])
    labels = np.tile(np.repeat(np.arange(2), size), (orders.size, 1))
    op = Green(np.array(green), np.array(receive), np.array(incident), labels, np.array([12., 12.]))
    data40 = cylinder_reference(truth, k, edges, read_radius, np.arange(41))
    tail = np.linalg.norm(data40[15:]) / np.linalg.norm(data40)
    return Case("cfp0_cyl__k2pi_m0to14_ring_full", op, truth,
                np.diff(edges**2), lambda point: cylinder_reference(
                    point, k, edges, read_radius, orders), float(tail))
