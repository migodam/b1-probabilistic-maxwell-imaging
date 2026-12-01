"""Check selected saved 96² Green entries using separate quadrature."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import hankel1

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / "data/audit/fine_geometry.npz"


def scalar_green(k, distance):
    return 1j * hankel1(0, k * distance) / 4


def point_to_square(k, center, port, h):
    delta = (center - port) / h
    def integrate_x(x):
        def evaluate_y(y):
            return scalar_green(k, h * np.hypot(delta[0] + x, delta[1] + y))
        return quad_vec(evaluate_y, -.5, .5, epsabs=2e-12)[0]
    return quad_vec(integrate_x, -.5, .5, epsabs=2e-12)[0]


def square_pair(k, dx, dy, h):
    def integrate_x(x):
        def evaluate_y(y):
            radius = h * np.hypot(dx + x, dy + y)
            return (1 - abs(x)) * (1 - abs(y)) * scalar_green(k, radius)
        return sum(quad_vec(evaluate_y, left, right, epsabs=3e-11)[0]
                   for left, right in ((-1, 0), (0, 1)))
    if dx == dy == 0:
        # The distribution of paired displacement is triangular, but this
        # native-axis adaptive integration uses no triangular coordinate transform.
        outer = quad_vec(integrate_x, 0, 1, epsabs=2e-9)[0]
        return 2 * outer
    return sum(quad_vec(integrate_x, left, right, epsabs=2e-10)[0]
               for left, right in ((-1, 0), (0, 1)))


def comparison(kind, index, value, stored):
    return dict(kind=kind, index=index, independent=[float(value.real), float(value.imag)],
                stored=[float(stored.real), float(stored.imag)], absolute_difference=float(abs(value - stored)))


def main():
    with np.load(GEOMETRY, allow_pickle=False) as data:
        k = float(data["wavenumber"])
        h = float(data["fine_cellwidth"])
        kernel = data["fine_Gii_pair_kernel"]
        centers = data["fine_centers"]
        results = []
        for dx, dy in ((0, 0), (1, 0), (1, 1), (2, 0), (4, 3), (31, 66), (95, 95)):
            results.append(comparison("square pair", (dy, dx), square_pair(k, dx, dy, h), kernel[dy, dx]))
        for loc, matrix in (("port_positions", "fine_Gio"), ("probe_positions", "fine_Gih")):
            pos = data[loc]
            stored = data[matrix]
            for cell, rx in ((0, 0), (47, 2), (4500, 4), (9215, len(pos) - 1)):
                value = point_to_square(k, centers[cell], pos[rx], h)
                results.append(comparison(matrix, (cell, rx), value, stored[cell, rx]))
    item = dict(entries=results, max_difference=max(row["absolute_difference"] for row in results))
    (HERE / "fine_quadrature_audit.json").write_text(json.dumps(item, indent=2) + "\n")
    print(item["max_difference"])


if __name__ == "__main__":
    main()
