"""Independent continuous PEC specimens and offline, volume-exact scoring.

Keep this file out of the online solver. Coordinates span [-1/2, 1/2]^3.
make() returns real contrast, before the common complex loss factor.
The four development specimens are the only ones used in selftest().
"""
from math import lcm
import operator
import numpy as np

THRESHOLD = 0.30
FAMILIES = ("elbow", "pockets", "eccentric", "crossed")
_GEN = "Inv_SLAM/Pillar3/Sol, 2026-12-13"


def _int(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("integer required")
    return operator.index(value)


def _rotation(rng):
    # A uniformly chosen proper signed permutation and three independent tilts.
    p = np.eye(3)[rng.permutation(3)]
    p[:2] *= rng.choice([-1., 1.], (2, 1))
    p[2] = np.cross(p[0], p[1])
    a, b, c = rng.uniform(-.055, .055, size=3)
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    return (p @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1.]])
            @ np.array([[cb, 0, sb], [0, 1., 0], [-sb, 0, cb]])
            @ np.array([[1., 0, 0], [0, ca, -sa], [0, sa, ca]]))


def metadata(index):
    """JSON-serializable default recipe. The explicit make(peak=...) overrides peak."""
    i = _int(index)
    if i in (0, -11, -12, -13):
        cohort = "phase"
        family = "layered_bore" if i == 0 else FAMILIES[-i - 11]
    elif -4 <= i <= 12:
        cohort = "dev" if i < 0 else "blind"
        family = FAMILIES[(abs(i) - 1) % 4]
    else:
        raise ValueError("use -4..-1 for dev, 0/-11/-12/-13 for phase, 1..12 for blind")
    peak = 9 if i <= 0 else (6, 9, 12)[(i - 1) // 4]
    seed = 361213400 + i
    rng = np.random.Generator(np.random.PCG64(seed))
    u = rng.uniform
    rot = _rotation(rng)
    if family == "elbow":
        size = u([.748, .710, .665], [.819, .797, .740])
        details = dict(thickness=u(.400, .455, 3).tolist())
    elif family == "pockets":
        size = u([.828, .620, .580], [.857, .680, .615])
        # Two disjoint rectangular voids with independent y,z faces.
        left, right = u(.173, .182, 2)
        gap = u(.152, .162)
        wall = (size[0] - left - right - gap) / 2
        x0 = -size[0] / 2 + wall
        x1 = size[0] / 2 - wall
        cavities = []
        for a, b in ((x0, x0 + left), (x1 - right, x1)):
            lo = np.r_[a, -size[1:] / 2 + u(.151, .180, 2)]
            hi = np.r_[b, size[1:] / 2 - u(.151, .180, 2)]
            cavities.append([lo.tolist(), hi.tolist()])
        details = dict(cavities=cavities)
    elif family == "eccentric":
        size = u([.813, .766, .742], [.843, .810, .782])
        shift = rng.standard_normal(3)
        shift *= u(.115, .145) / np.linalg.norm(shift)
        details = dict(inner_fraction=u(.435, .450, 3).tolist(),
                       offset=shift.tolist(), shell=u(.57, .72))
    elif family == "crossed":
        size = u([.762, .645, .658], [.801, .685, .685])
        details = dict(x_bore=u([-.033, -.033, .119], [.033, .033, .138]).tolist(),
                       z_bore=u([-.033, -.033, .119], [.033, .033, .138]).tolist())
    else:
        size = u([.765, .636, .610], [.805, .679, .651])
        details = dict(z_bore=u([-.070, -.040, .132], [.070, .040, .155]).tolist(),
                       split=u(-.065, .065), lower=u(.51, .68))
    extent = np.abs(rot) @ (size / 2)
    margin = np.minimum(.046, .494 - extent)
    if margin.min() <= 0 or abs(np.linalg.det(rot) - 1.) > 1.e-12:
        raise RuntimeError("orientation or object extent outside the design")
    center = u(-1., 1., 3) * margin
    return dict(index=i, cohort=cohort, family=family, peak=peak, seed=seed,
                generator=_GEN, center=center.tolist(), rotation=rot.tolist(),
                lengths=size.tolist(), **details)


def _value(x, y, z, spec):
    """Contrast divided by peak contrast at local coordinates."""
    a, b, c = np.asarray(spec["lengths"]) / 2
    family = spec["family"]
    if family == "eccentric":
        s, t, u = spec["offset"]
        d, e, f = spec["inner_fraction"]
        outer = (x / a)**2 + (y / b)**2 + (z / c)**2 <= 1
        inner = (((x / a - s) / d)**2 + ((y / b - t) / e)**2
                 + ((z / c - u) / f)**2 <= 1)
        return np.where(inner, 1., outer * spec["shell"])
    mat = (np.abs(x) <= a) & (np.abs(y) <= b) & (np.abs(z) <= c)
    if family == "elbow":
        d, e, f = spec["thickness"]
        low_x, low_y, low_z = x <= d - a, y <= e - b, z <= f - c
        return mat & ((low_x & low_y) | (low_y & low_z) | (low_z & low_x))
    if family == "pockets":
        for lo, hi in spec["cavities"]:
            mat &= ~((lo[0] < x) & (x < hi[0]) & (lo[1] < y) & (y < hi[1])
                     & (lo[2] < z) & (z < hi[2]))
        return mat
    dx, dy, r = spec["z_bore"]
    mat &= (x - dx)**2 + (y - dy)**2 >= r**2
    if family == "crossed":
        dy, dz, r = spec["x_bore"]
        return mat & ((y - dy)**2 + (z - dz)**2 >= r**2)
    return mat * np.where(z < spec["split"], spec["lower"], 1.)


def make(index, n, peak=None, samples=6):
    """Integrate from a fresh continuous recipe on each grid, without resampling."""
    n, s = _int(n), _int(samples)
    spec = metadata(index)
    p = float(spec["peak"] if peak is None else peak)
    if n <= 0 or s <= 0 or not np.isfinite(p) or p <= 1.:
        raise ValueError("positive sizes and peak relative permittivity above one required")
    line = (np.arange(n * s, dtype=float) + .5) / (n * s) - .5
    cx, cy, cz = spec["center"]
    R = np.asarray(spec["rotation"])
    v = line[None, :, None] - cy
    w = line[None, None, :] - cz
    out = np.empty((n, n, n), float)
    for j in range(n):
        u = line[j * s:(j + 1) * s, None, None] - cx
        xyz = [R[0, k]*u + R[1, k]*v + R[2, k]*w for k in range(3)]
        slab = _value(*xyz, spec)
        out[j] = slab.reshape(s, n, s, n, s).mean(axis=(0, 2, 4), dtype=np.float64)
    return (p - 1.) * out


def _cube(a):
    x = np.asarray(a)
    if np.iscomplexobj(x) or x.size == 0:
        raise ValueError("nonempty real contrast expected")
    if x.ndim == 1:
        n = round(x.size**(1/3))
        x = x.reshape(n, n, n)
    if x.ndim != 3 or len(set(x.shape)) != 1 or not np.all(np.isfinite(x)):
        raise ValueError("finite cubic data expected")
    return x.astype(np.float64, copy=False)


def _partition(n, m):
    scale = lcm(n, m)
    p, q = scale // n, scale // m
    cuts = np.union1d(np.arange(n + 1) * p, np.arange(m + 1) * q)
    return cuts[:-1] // p, cuts[:-1] // q, np.diff(cuts), scale


def project(truth, m):
    """Average a piecewise-constant source onto an m³ grid. Offline use only."""
    x, m = _cube(truth), _int(m)
    if m < 1:
        raise ValueError("positive projection size required")
    i, j, length, scale = _partition(len(x), m)
    P = np.zeros((m, len(x)), float)
    P[j, i] = length / (scale // m)
    return np.einsum("ia,jb,kc,abc->ijk", P, P, P, x, optimize=True)


def score(estimate, truth):
    """Threshold each volume on its native grid, then integrate on the union of cuts."""
    x, y = _cube(estimate), _cube(truth)
    i, j, length, scale = _partition(len(x), len(y))
    w = length / scale
    weight = w[:, None, None] * w[None, :, None] * w[None, None, :]
    X, Y = x[np.ix_(i, i, i)], y[np.ix_(j, j, j)]
    U, B = X >= THRESHOLD, Y >= THRESHOLD
    v = project(y, len(x))
    V = v >= THRESHOLD
    y2 = float(np.mean(y*y))
    if not B.any() or y2 <= 0.:
        raise ValueError("reference must have support and positive contrast energy")
    vol = float(weight[B].sum())
    hit, union = weight[U & B].sum(), weight[U | B].sum()
    err = weight * (X - Y)**2
    # Sharp individual bounds for arbitrary free piecewise-constant estimates.
    proj = v[np.ix_(i, i, i)]
    floor = np.sqrt(np.sum(weight * (proj - Y)**2) / y2)
    occ = np.clip(project((y >= THRESHOLD).astype(float), len(x)), 0., 1.).ravel()
    cum = np.cumsum(np.sort(occ)[::-1])
    ceiling = (cum / (occ.sum() + np.arange(1, len(cum) + 1) - cum)).max()
    rel = np.sqrt(err.sum() / y2)
    iou = hit / union
    if rel + 1.e-10 < floor or iou > ceiling + 1.e-10:
        raise ArithmeticError("estimates violate a grid bound")
    fine_volume = weight[U].sum() / vol
    image = x >= THRESHOLD
    d = dict(fine_rel=rel, fine_iou=iou,
             fine_inside=np.sqrt(err[B].sum() / np.sum(weight[B]*Y[B]**2)),
             fine_background=np.sqrt(np.sum(weight[~B]*X[~B]**2) / weight[~B].sum()) if not B.all() else 0.,
             fine_volume=fine_volume, fine_vol=fine_volume, true_volume=vol,
             estimated_volume=weight[U].sum(), floor=floor, ceiling=ceiling,
             rel=np.linalg.norm(x-v) / np.linalg.norm(v),
             iou=(image & V).sum() / (image | V).sum() if (image | V).any() else 1.,
             peak=x.max(), true_peak=y.max())
    return {k: float(z) for k, z in d.items()}



def selftest():
    """Use only synthetic array tests and the four designated development specimens."""
    rng = np.random.default_rng(817344)
    norm = np.linalg.norm
    for m, n in ((2, 3), (3, 5), (4, 3), (4, 4), (5, 6), (6, 12)):
        x = rng.uniform(0., 1., (m,)*3)
        y = rng.uniform(0., 1., (n,)*3)
        z = score(x.ravel(), y)
        L = lcm(m, n)
        X = np.kron(x, np.ones((L // m,)*3))
        Y = np.kron(y, np.ones((L // n,)*3))
        I, J = X >= THRESHOLD, Y >= THRESHOLD
        mat = Y.reshape(m, L//m, m, L//m, m, L//m).mean(axis=(1, 3, 5))
        np.testing.assert_allclose(project(y, m), mat, rtol=0, atol=4.e-14)
        ideal = np.kron(mat, np.ones((L // m,)*3))
        direct = dict(fine_rel=norm(X-Y)/norm(Y), fine_iou=np.sum(I & J)/np.sum(I | J),
                      fine_inside=norm(X[J]-Y[J])/norm(Y[J]),
                      fine_background=np.sqrt(np.mean(X[~J]**2)),
                      fine_volume=I.sum()/J.sum(), floor=norm(ideal-Y)/norm(Y),
                      rel=norm(x-mat)/norm(mat))
        if m == 2:
            # Exhaust all 2^8 supports, independently of the occupancy sorting rule.
            ious = []
            for code in range(256):
                F = ((code >> np.arange(8)) & 1).reshape((2,)*3)
                H = np.kron(F, np.ones((L // m,)*3, dtype=int)).astype(bool)
                ious.append((H & J).sum()/(H | J).sum())
            direct["ceiling"] = max(ious)
        for k, val in direct.items():
            np.testing.assert_allclose(z[k], val, rtol=0., atol=4.e-14, err_msg=k)
        np.testing.assert_allclose(z["fine_rel"]**2,
            z["floor"]**2 + (1-z["floor"]**2)*z["rel"]**2, rtol=0., atol=4.e-14)
    print("Six common-grid checks and exhaustive 2^3 IoU ceiling passed.")
    print("development index, m, n, nonzero, floor, ceiling, IoU of mean projection")
    for k in (-1, -2, -3, -4):
        for m, n in ((5, 10), (6, 12), (7, 14)):
            y = make(k, n)
            np.testing.assert_array_equal(y, make(k, n, peak=9))
            if y.max() != 8. or y.min() != 0.:
                raise AssertionError("unexpected development contrast range")
            z = score(project(y, m), y)
            np.testing.assert_allclose(z["fine_rel"], z["floor"], rtol=0., atol=4.e-14)
            print(k, m, n, np.count_nonzero(y), *(f"{z[f]:.6f}" for f in
                                                ("floor", "ceiling", "fine_iou")))


if __name__ == "__main__":
    selftest()
