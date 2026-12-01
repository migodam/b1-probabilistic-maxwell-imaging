"""Frozen material functions for offline acquisition and scoring only.

SRAP continuous-coordinate sampler copied from
research/srap_cie_array_study_20261121/data2d.py with its original seeds and
the original stroke implementation from limited_aperture_routed_dr_20261120.
Austria and two exemplars use the registered R8 and 20261120 killtest shapes.
"""
import numpy as np

MATERIAL_SEED = 20261121021
FAMILY_SEED = 20261121022
FAMILY_NAMES = (
    "notched_eccentric_shell",
    "offset_elliptical_rings",
    "elliptical_triplet",
    "offset_angular_arms",
    "eccentric_layered_core",
    "hollow_polygon_and_bars",
)
FAMILIES = np.random.default_rng(FAMILY_SEED).permutation(np.repeat(np.arange(6), 4))
EXAMPLES = {
    "austria_eps4_400MHz": (101, 4.0),
    "austria_eps5p5_400MHz": (102, 5.5),
    "new_double_rings": (103, 5.5),
    "new_eccentric_shell": (104, 6.5),
}
CONFIRMATION = tuple(f"s2d_{index:03d}" for index in range(5, 17)) + tuple(EXAMPLES)
DEVELOPMENT = ("s2d_001",)
SHELL = "new_eccentric_shell"



def circle(x, y, cx, cy, r):
    return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2


def stroke(x, y, vertices, r):
    p = np.c_[x, y]
    d2 = np.full(len(p), np.inf)
    for a, b in zip(vertices[:-1], vertices[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = b - a
        t = np.clip((p - a) @ v / (v @ v), 0.0, 1.0)
        d2 = np.minimum(d2, np.sum((p - a - t[:, None] * v) ** 2, axis=1))
    return d2 <= r ** 2


def rotated_xy(points, angle, translation):
    c, s = np.cos(angle), np.sin(angle)
    return (points - translation) @ np.array([[c, -s], [s, c]])


def ellipse(x, y, cx, cy, a, b):
    return ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1


def random_material(points, index, family):
    rng = np.random.default_rng(np.random.SeedSequence([MATERIAL_SEED, index]))
    angle = rng.uniform(-np.pi, np.pi)
    translation = rng.uniform(-0.075, 0.075, 2)
    scale = rng.uniform(0.85, 1.07, 2)
    x, y = (rotated_xy(points, angle, translation) / scale).T
    contrast = rng.uniform(2.4, 4.1)
    aspect = rng.uniform(0.8, 1.20)
    shift = rng.uniform(-0.065, 0.065, 5)

    if family == 0:
        hole = ellipse(x, y, 0.09 + shift[0], -0.10 + shift[1], 0.32, 0.29)
        outer = ellipse(x, y, 0, 0, 0.58, 0.53 * aspect)
        angle = np.arctan2(y, x)
        notch = np.abs(angle - (0.9 + 4 * shift[2])) < rng.uniform(0.12, 0.30)
        island = ellipse(x, y, 0.10 + shift[0], -0.15 + shift[1],
                         0.10 + shift[3] / 2, 0.11 + shift[4] / 2)
        return contrast * (outer & ~hole & ~notch) + 0.72 * contrast * island

    if family == 1:
        first = ellipse(x, y, -0.32 + shift[0], 0.28 + shift[1], 0.29, 0.25 * aspect)
        first &= ~ellipse(x, y, -0.34 + shift[0], 0.29 + shift[1], 0.15 + shift[4], 0.13)
        second = ellipse(x, y, 0.34 + shift[2], -0.29 + shift[3], 0.28, 0.30 / aspect)
        second &= ~ellipse(x, y, 0.32 + shift[2], -0.31 + shift[3], 0.13, 0.15 + shift[4])
        return contrast * np.maximum(first.astype(float), rng.uniform(0.72, 0.98) * second)

    if family == 2:
        first = ellipse(x, y, -0.36 + shift[0], 0.22 + shift[1], 0.20, 0.23 * aspect)
        second = ellipse(x, y, 0.34 + shift[2], 0.23 + shift[3], 0.21 * aspect, 0.20)
        third = ellipse(x, y, 0.02 + shift[4], -0.35 + shift[1], rng.uniform(0.16, 0.27), 0.25)
        return contrast * np.maximum.reduce([first.astype(float),
                                               rng.uniform(0.68, 0.95) * second,
                                               rng.uniform(0.72, 0.97) * third])

    if family == 3:
        first = stroke(x, y, [[-0.62, -0.20 + shift[0]], [-0.20, -0.20],
                                      [-0.01 + shift[1], 0.09], [0.54, 0.09 + shift[2]]],
                               rng.uniform(0.09, 0.15))
        second = stroke(x, y, [[-0.45, 0.32 + shift[3]], [0.02, 0.32],
                                       [0.29, 0.47 + shift[4]]], rng.uniform(0.07, 0.12))
        third = ellipse(x, y, 0.39 + shift[1], -0.32 + shift[2], 0.19, 0.13 * aspect)
        return contrast * np.maximum.reduce([first.astype(float),
                                               rng.uniform(0.55, 0.94) * second,
                                               rng.uniform(0.75, 0.96) * third])

    if family == 4:
        outer = ellipse(x, y, 0, 0, 0.62, 0.51 * aspect)
        cavity = ellipse(x, y, shift[0], shift[1], 0.40, 0.34 * aspect)
        core = ellipse(x, y, shift[2], -0.07 + shift[3], 0.22 + shift[4], 0.18 / aspect)
        return rng.uniform(1.3, 2.4) * (outer & ~cavity & ~core) + contrast * core

    box = (np.abs(x + 0.23 + shift[0]) < 0.29) & (np.abs(y + 0.06 + shift[1]) < 0.32 * aspect)
    box &= ~((np.abs(x + 0.23 + shift[2]) < 0.14) & (np.abs(y + 0.06 + shift[1]) < 0.16))
    bar1 = (np.abs(x - 0.38 + shift[3]) < 0.12) & (np.abs(y - 0.10 + shift[4]) < 0.32)
    bar2 = (np.abs(x - 0.22 + shift[1]) < 0.18) & (np.abs(y + 0.48 + shift[2]) < 0.08)
    return contrast * np.maximum.reduce([box.astype(float), 0.82 * bar1, 0.66 * bar2])


def austria(coords, epsilon_r):
    x,y=np.asarray(coords).T
    disks=((x-.3)**2+(y-.6)**2<=.2**2)|((x+.3)**2+(y-.6)**2<=.2**2)
    r2=x*x+(y+.2)**2;return ((disks|((r2>=.3**2)&(r2<=.6**2)))*(epsilon_r-1)).astype(float)


def material(object_id, coords):
    """Evaluate chi=epsilon_r-1 at the given physical x,y coordinates."""
    if object_id.startswith("s2d_"):
        index = int(object_id[-3:])
        family = FAMILIES[index - 1]
        return random_material(coords, index, family), index, FAMILY_NAMES[family]

    index, epsilon_r = EXAMPLES[object_id]
    if index < 103:
        return austria(coords, epsilon_r), index, "austria"

    # Preserved random pose from run_killtest.py, A_CASES indices 6, 7.
    original_index = index - 97
    rng = np.random.default_rng(20261120000 + original_index)
    offset = rng.uniform(-.045, .045, 2)
    angle = rng.uniform(-.22, .22)
    c, s = np.cos(angle), np.sin(angle)
    x, y = ((coords - offset) @ np.array([[c, -s], [s, c]])).T
    if original_index == 6:
        mask = (
            (circle(x, y, -.39, .05, .34) & ~circle(x, y, -.39, .05, .20))
            | (circle(x, y, .35, -.17, .30) & ~circle(x, y, .35, -.17, .17))
        )
        chi = (epsilon_r - 1) * np.where(x < 0, 1., .88) * mask
        return chi, index, "double_rings"

    mask = circle(x, y, .02, -.06, .54) & ~circle(x, y, .16, .03, .30)
    core = circle(x, y, .12, .01, .13)
    chi = (epsilon_r - 1) * (mask + .72 * core)
    return chi, index, "closed_eccentric_cavity"
