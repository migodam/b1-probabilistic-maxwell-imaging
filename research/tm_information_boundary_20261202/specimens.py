"""Offline continuous geometries and subpixel volume fractions, with D=1."""

from dataclasses import dataclass

import numpy as np


WIDTH = 1.2
RX_RADIUS = 0.9
LOSS = 0.05
BOUNDS = (0.0, 3.0)
SPECIMENS = ("tm01", "tm02", "tm03", "tm04")
DESCRIPTION = {
    "tm01": "closed circular shell and air cavity",
    "tm02": "separated strong and weak disks",
    "tm03": "closed outer ring with nested offset elliptical ring and weak core",
    "tm04": "notched strong polygon with two weak elliptical inclusions",
}


@dataclass(frozen=True)
class Raster:
    m: np.ndarray
    strong: np.ndarray
    weak: np.ndarray
    cavity: np.ndarray
    background: np.ndarray


def rotated(x, y, theta):
    c, s = np.cos(theta), np.sin(theta)
    return c * x + s * y, -s * x + c * y


def ellipse(x, y, x0, y0, a, b, angle=0.0):
    u, v = rotated(x - x0, y - y0, angle)
    return (u / a) ** 2 + (v / b) ** 2


def polygon(x, y, vertices):
    inside = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
    for (x0, y0), (x1, y1) in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
        if y0 != y1:
            crossing = (y0 > y) != (y1 > y)
            inside ^= crossing & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


def domains(specimen, x, y):
    """Continuous m and masks for target amplitudes and protected interiors."""
    r2 = x**2 + y**2
    if specimen == "tm01":
        strong = (r2 <= .5**2) & (r2 >= .34**2)
        weak = np.zeros_like(strong)
        cavity = r2 < .30**2
        m = 2.0 * strong
    elif specimen == "tm02":
        u, v = rotated(x, y, np.pi / 7)
        strong = (u + .22)**2 + v**2 <= .28**2
        weak = (u - .335)**2 + v**2 <= .165**2
        cavity = np.zeros_like(strong)
        m = 2.0 * strong + .35 * weak
    elif specimen == "tm03":
        inner = ellipse(x, y, -.045, .040, .28, .22, -.37)
        outside = (r2 <= .5**2) & (r2 >= .415**2)
        middle = (inner <= 1) & (inner >= .57**2)
        strong = outside | middle
        weak = ellipse(x, y, -.033, .023, .079, .054, .34) <= 1
        cavity = (inner < .50**2) & ~weak
        m = 1.8 * outside + 1.35 * middle + .32 * weak
    elif specimen == "tm04":
        u, v = rotated(x, y, np.pi / 10)
        vertices = ((-.50, .0), (-.36, -.26), (-.14, -.14), (-.02, -.41),
                    (.24, -.33), (.25, -.09), (.50, .0), (.30, .19),
                    (.04, .18), (-.07, .41), (-.31, .32), (-.35, .10))
        notch = ellipse(u, v, -.18, .13, .076, .10, -.41) <= 1
        strong = polygon(u, v, vertices) & ~notch
        internal = ellipse(u, v, -.18, .13, .057, .069, -.41) <= 1
        external = ellipse(u, v, .30, .267, .092, .042, -.37) <= 1
        weak = internal | (external & ~strong)
        cavity = notch & ~internal
        m = 1.9 * strong + .38 * weak
    else:
        raise ValueError(f"Unknown specimen {specimen!r}")
    background = (m == 0) & ~cavity
    return Raster(m, strong, weak, cavity, background)


def render(specimen, side, subpixels=7, *, variant="base"):
    """Average continuous material and regions using fixed midpoint subcells."""
    side, subpixels = int(side), int(subpixels)
    if min(side, subpixels) < 1:
        raise ValueError("Positive side and subpixel count are required")
    if variant not in ("base", "no_weak", "stronger_weak", "fill_cavity", "axisym_pair"):
        raise ValueError(f"Unknown material variant {variant!r}")
    h = WIDTH / side
    axis = (np.arange(side) + .5) * h - WIDTH / 2
    offsets = ((np.arange(subpixels) + .5) / subpixels - .5) * h
    x, y = axis[None, :], axis[:, None]
    accumulators = np.zeros((5, side, side))
    for dx in offsets:
        for dy in offsets:
            values = domains(specimen, x + dx, y + dy)
            m = values.m
            if variant == "no_weak":
                m = np.where(values.weak, 0, m)
            elif variant == "stronger_weak":
                m = m + .6 * values.weak
            elif variant == "fill_cavity":
                fill = (x + dx)**2 + (y + dy)**2 < .34**2 if specimen == "tm01" else values.cavity
                m = m + 1.5 * fill
            elif variant == "axisym_pair":
                if specimen != "tm01":
                    raise ValueError("axisym_pair applies only to the closed circular shell")
                r2 = (x + dx)**2 + (y + dy)**2
                inner = (r2 >= .36**2) & (r2 < .40**2)
                outer = (r2 >= .44**2) & (r2 < .48**2)
                weight = (.40**2 - .36**2) / (.48**2 - .44**2)
                m = m + .35 * (inner.astype(float) - weight * outer)
            accumulators += (m, values.strong, values.weak, values.cavity, values.background)
    return Raster(*(accumulators / subpixels**2))


def truth_m(specimen, side, subpixels=7, *, variant="base"):
    return render(specimen, side, subpixels, variant=variant).m
