"""Smoothed isotropic TV on the normalized square, with exact derivatives."""

from __future__ import annotations

import numpy as np


TV_WEIGHT = 3.0e-4
TV_EPSILON = 0.02


def _difference(a, n):
    grid = a.reshape(a.shape[:-1] + (n, n))
    dx = np.zeros_like(grid)
    dy = np.zeros_like(grid)
    dx[..., :-1, :] = n * (grid[..., 1:, :] - grid[..., :-1, :])
    dy[..., :, :-1] = n * (grid[..., :, 1:] - grid[..., :, :-1])
    return dx, dy


def _difference_adjoint(dx, dy, n):
    out = np.zeros_like(dx)
    out[..., :-1, :] -= dx[..., :-1, :]
    out[..., 1:, :] += dx[..., :-1, :]
    out[..., :, :-1] -= dy[..., :, :-1]
    out[..., :, 1:] += dy[..., :, :-1]
    return (n * out).reshape(dx.shape[:-2] + (n * n,))


class TV:
    """Mean Charbonnier TV with zero differences at the right and top edge."""

    def __init__(self, n, weight=TV_WEIGHT, epsilon=TV_EPSILON):
        self.n = n
        self.weight = weight
        self.epsilon = epsilon
        self.curvature_bound = 8.0 * weight / epsilon

    def value(self, m):
        dx, dy = _difference(m, self.n)
        scale = np.sqrt(dx * dx + dy * dy + self.epsilon**2)
        return self.weight * (scale - self.epsilon).mean(axis=(-2, -1))

    def value_grad(self, m):
        dx, dy = _difference(m, self.n)
        scale = np.sqrt(dx * dx + dy * dy + self.epsilon**2)
        norm = self.weight / (self.n * self.n)
        values = self.weight * (scale - self.epsilon).mean(axis=(-2, -1))
        return values, norm * _difference_adjoint(dx / scale, dy / scale, self.n)

    def hessian(self, m):
        """Return the action of the smooth TV Hessian at the current material."""
        dx, dy = _difference(m, self.n)
        scale = np.sqrt(dx * dx + dy * dy + self.epsilon**2)
        ax = dx / scale
        ay = dy / scale
        norm = self.weight / (self.n * self.n)

        def apply(direction):
            vx, vy = _difference(direction, self.n)
            dot = ax * vx + ay * vy
            return norm * _difference_adjoint((vx - ax * dot) / scale,
                                               (vy - ay * dot) / scale, self.n)

        return apply

    def grad(self, m):
        return self.value_grad(m)[1]

    def hvp(self, m, direction):
        return self.hessian(m)(direction)
