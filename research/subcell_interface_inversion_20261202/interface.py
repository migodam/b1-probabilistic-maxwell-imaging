"""Cell fractions and unknown material levels for TE/TM weak scattering."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags, hstack


@dataclass
class InterfaceCache:
    partials: np.ndarray
    amplitude_shape: tuple
    pol: str


def _sobel(n, axis):
    """Outward gradient on a unit cell, using a zero-contrast exterior."""
    row, col, entries = [], [], []
    y, x = np.indices((n, n))
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            derivative, transverse = (dx, dy) if axis == 'x' else (dy, dx)
            if derivative == 0:
                continue
            jy, jx = y + dy, x + dx
            valid = (jy >= 0) & (jy < n) & (jx >= 0) & (jx < n)
            row.extend((n * y + x)[valid])
            col.extend((n * jy + jx)[valid])
            entries.extend(np.full(valid.sum(), -derivative * (2-abs(transverse))/8))
    return coo_matrix((entries, (row, col)), shape=(n*n, n*n)).tocsr()


def _plane_quantile(f, a, b):
    safe_a = np.maximum(a, 1e-15)
    tail = b / (2*safe_a)
    low, high = f < tail, f > 1-tail
    product = 2*a*b
    lower = np.sqrt(product*f)
    upper = np.sqrt(product*(1-f))
    q = np.where(low, lower, np.where(high, a+b-upper, a*f + b/2))
    safe_b = np.maximum(b, 1e-15)
    qf = np.where(low, a*b/np.maximum(lower, 1e-15),
                  np.where(high, a*b/np.maximum(upper, 1e-15), a))
    qa = np.where(low, lower/(2*safe_a), np.where(high, 1-upper/(2*safe_a), f))
    qb = np.where(low, lower/(2*safe_b), np.where(high, 1-upper/(2*safe_b), .5))
    return q-(a+b)/2, qf, qa-.5, qb-.5


def _plane_cdf(q, a, b):
    """Area below a plane, and partials with respect to q and axis lengths."""
    safe_a, safe_b = np.maximum(a, 1e-15), np.maximum(b, 1e-15)
    product = safe_a*safe_b
    low, high = q < b, q > a
    trailing = np.clip(a+b-q, 0., a+b)
    lower = np.clip(q, 0., a+b)
    area = np.where(low, lower**2/(2*product),
                    np.where(high, 1.-trailing**2/(2*product), (q-b/2)/safe_a))
    tail_slope = trailing/product
    dq = np.where(low, lower/product, np.where(high, tail_slope, 1./safe_a))
    da = np.where(low, -area/safe_a, np.where(high, (1-area)/safe_a-tail_slope, -area/safe_a))
    db = np.where(low, -area/safe_b, np.where(high, (1-area)/safe_b-tail_slope, -.5/safe_a))
    active = (q > 0) & (q < a+b)
    return np.clip(area, 0., 1.), np.where(active, dq, 0.), np.where(active, da, 0.), np.where(active, db, 0.)


def _cube_difference(center, width):
    # A centered divided difference of the positive-part cube. Factoring
    # the difference keeps the expression and its gradient stable at width 0.
    width_safe = np.maximum(width, np.finfo(float).tiny)
    fraction = np.clip(.5 + center/width_safe, 0., 1.)
    full = center >= width/2
    return (np.where(full, 3*center**2+width**2/4, width**2*fraction**3),
            np.where(full, 6*center, 3*width*fraction**2),
            np.where(full, width/2, width*fraction**2*(1.5-fraction)))


def _ramp_cdf(q, a, b, width, derivatives=True):
    """Convolution of a rectangular cut with a centered uniform ramp.

    The two absolute projected side lengths are a and b, with a >= b.
    Width is in the same units and provides analytic integration through
    axis-aligned interfaces and through transitions between adjacent pieces.
    """
    denom = 6*a*width
    position = -abs(q)
    value, derivative, pa, pb, dw = 0., 0., 0., 0., 0.
    for sign_a in (-1., 1.):
        for sign_w in (-1., 1.):
            sign = sign_a * sign_w
            position_j = position + (sign_a*a + sign_w*width)/2
            integral, diff, diff_b = _cube_difference(position_j, b)
            value = value + sign*integral
            if derivatives:
                derivative = derivative + sign*diff
                pa = pa + sign*sign_a*diff/2
                pb = pb + sign*diff_b
                dw = dw + sign*sign_w*diff/2
    bound = (a+b+width)/2
    inside = abs(q) < bound
    lower = np.where(inside, np.clip(value/denom, 0., .5), 0.)
    result = np.where(q >= 0, 1-lower, lower)
    if not derivatives:
        return result
    orient = np.where(q >= 0, -1., 1.)
    return (result, np.where(inside, derivative/denom, 0.),
            np.where(inside, orient*(pa/denom-lower/a), 0.),
            np.where(inside, orient*pb/denom, 0.),
            np.where(inside, orient*(dw/denom-lower/width), 0.))


def _ramp_quantile(f, a, b, width):
    bound = (a+b+width)/2
    left, right = -bound, bound
    for _ in range(40):
        mid = (left+right)/2
        low = _ramp_cdf(mid, a, b, width, derivatives=False) < f
        left = np.where(low, mid, left)
        right = np.where(low, right, mid)
    offset = np.where(f == 0., -bound, np.where(f == 1., bound, (left+right)/2))
    _, dq, da, db, dw = _ramp_cdf(offset, a, b, width)
    safe = np.maximum(dq, 1e-12)
    return offset, 1/safe, -da/safe, -db/safe, -dw/safe


class Interface:
    """An occupancy value and a dielectric contrast shared by both polarizations.

    A regularized Sobel direction controls the effective anisotropy. Higher
    internal coefficient resolution integrates the volume-conserving planar
    interface over subcells while reusing every parent parameter.
    """

    def __init__(self, n=32, refine=1, normal_floor=.025, side=2., ramp_width=.05):
        if n < 1 or refine < 1 or normal_floor <= 0 or side <= 0 or ramp_width < 0:
            raise ValueError('Use positive grid size, refinement, normal floor, and physical side')
        self.n, self.refine, self.normal_floor, self.side = n, refine, normal_floor, side
        self.ramp_width = ramp_width
        self.gx, self.gy = _sobel(n, 'x'), _sobel(n, 'y')
        self.parent = np.arange(n*n).reshape(n, n).repeat(refine, axis=0).repeat(refine, axis=1).ravel()

    def _direction(self, phi):
        phi = np.asarray(phi, dtype=float).reshape(self.n, self.n)
        return phi, (self.gx @ phi.ravel()).reshape(phi.shape), (self.gy @ phi.ravel()).reshape(phi.shape)

    def _lengths(self, gx, gy):
        abs_x, abs_y = abs(gx), abs(gy)
        major_x = abs_x >= abs_y
        return np.where(major_x, abs_x, abs_y), np.where(major_x, abs_y, abs_x), major_x

    def _plane(self, f, gx, gy):
        a, b, major_x = self._lengths(gx, gy)
        norm = np.sqrt(gx**2+gy**2+self.normal_floor**2)
        width = self.ramp_width*norm
        if self.ramp_width > 0:
            # When g is numerically zero, the isotropic background occupies
            # the entire cell. The g² weight makes the splice negligible.
            significant = gx**2+gy**2 > 2e-16
            a = np.maximum(a, 1e-8)
            offset, pf, pa, pb, pw = _ramp_quantile(f, a, b, width)
        else:
            significant = a > 0
            offset, pf, pa, pb = _plane_quantile(f, a, b)
            pw = np.zeros_like(f)
        return a, b, major_x, significant, norm, width, offset, pf, pa, pb, pw

    def _blend(self, gx, gy):
        square = gx**2+gy**2
        floor = self.normal_floor**2
        weight = square/(square+floor)
        slope = floor/(square+floor)**2
        if self.ramp_width > 0:
            lower, width = 2e-16, 6e-16
            t = np.clip((square-lower)/width, 0., 1.)
            cutoff = t**2*(3-2*t)
            cutoff_slope = 6*t*(1-t)/width
            slope = cutoff*slope+cutoff_slope*weight
            weight *= cutoff
        return weight, 2*gx*slope, 2*gy*slope

    def _refined_fractions(self, f, gx, gy):
        r = self.refine
        if r == 1:
            return f, np.ones_like(f), np.zeros_like(f), np.zeros_like(f)
        select = (slice(None), slice(None), None, None)
        values = self._plane(f, gx, gy)
        a, b, major_x, _, norm, width, offset, pf, pa, pb, pw = (v[select] for v in values)
        f, gx, gy = f[select], gx[select], gy[select]
        axis = (np.arange(r)+.5)/r-.5
        x, y = axis[None, None, None, :], axis[None, None, :, None]
        distance = r*(offset - gx*x - gy*y)
        if self.ramp_width > 0:
            cut, d, da, db, dw = _ramp_cdf(distance, a, b, r*width)
            partial_a = da + d*r*pa
            partial_b = db + d*r*pb
            partial_w = r*(dw+d*pw)
        else:
            cut, d, da, db = _plane_cdf(distance+(a+b)/2, a, b)
            partial_a = da + d*(r*pa+.5)
            partial_b = db + d*(r*pb+.5)
            partial_w = 0.
        cx = np.sign(gx)*np.where(major_x, partial_a, partial_b) - r*d*x
        cy = np.sign(gy)*np.where(major_x, partial_b, partial_a) - r*d*y
        cx += partial_w*self.ramp_width*gx/norm
        cy += partial_w*self.ramp_width*gy/norm
        w, wx, wy = self._blend(gx, gy)
        pure = (f == 0.) | (f == 1.)
        cut = np.where(pure, f, cut)
        sub_f = f + w*(cut-f)
        sub_pf = 1-w + w*r*d*pf
        sub_px = wx*(cut-f) + w*cx
        sub_py = wy*(cut-f) + w*cy
        # Conserve the one-sided derivative when a phase first enters a
        # pure cell. For an exactly axis-aligned cut share the edge uniformly.
        projected_center = gx*x + gy*y
        first = projected_center == projected_center.min(axis=(-2, -1), keepdims=True)
        last = projected_center == projected_center.max(axis=(-2, -1), keepdims=True)
        entry = np.where(f == 0., first, last)
        sub_pf = np.where(pure, 1-w + w*r**2*entry/entry.sum(axis=(-2, -1), keepdims=True), sub_pf)
        sub_px = np.where(pure, 0., sub_px)
        sub_py = np.where(pure, 0., sub_py)

        def layout(values):
            return values.transpose(0, 2, 1, 3).reshape(self.n*r, self.n*r)

        return tuple(map(layout, (sub_f, sub_pf, sub_px, sub_py)))

    def coefficients(self, phi, amplitude, pol):
        """Return coefficients and the decoder tape for JVP, VJP, or sparse Jacobian."""
        f, gx, gy = self._direction(phi)
        amplitude = np.asarray(amplitude, dtype=float)
        if amplitude.shape not in ((), (self.n, self.n)):
            raise ValueError('Amplitude must be scalar or an n × n array of dielectric contrast')
        if pol not in ('TE', 'TM'):
            raise ValueError('Use TE or TM')
        amplitude_shape = amplitude.shape
        a = np.broadcast_to(amplitude, f.shape)
        f, pf, px, py = self._refined_fractions(f, gx, gy)
        m = self.n*self.refine
        gx, gy = gx.ravel()[self.parent].reshape(m, m), gy.ravel()[self.parent].reshape(m, m)
        a = a.ravel()[self.parent].reshape(m, m)
        eps = 1. + f*a
        if pol == 'TM':
            result = eps
            partials = np.stack((a*pf, a*px, a*py, f), axis=-1)[:, :, None, :]
        else:
            tangent = np.stack((gy**2, gx**2, -gx*gy), axis=-1)
            tx = np.stack((np.zeros_like(gx), 2*gx, -gy), axis=-1)
            ty = np.stack((2*gy, np.zeros_like(gy), -gx), axis=-1)
            g2 = (gx**2 + gy**2 + self.normal_floor**2)[..., None]
            projector = tangent/g2
            projx = (tx-2*gx[..., None]*projector)/g2
            projy = (ty-2*gy[..., None]*projector)/g2
            eye = np.array([1., 1., 0.])
            inv_tangent = 1/eps
            inv_normal = 1-f+f/(1+a)
            gap = (inv_normal-inv_tangent)[..., None]
            result = inv_tangent[..., None]*eye + gap*projector
            df = (-a/eps**2)[..., None]*(eye-projector) + (-1+1/(1+a))[..., None]*projector
            da = (-f/eps**2)[..., None]*(eye-projector) + (-f/(1+a)**2)[..., None]*projector
            partials = np.stack((df*pf[..., None], df*px[..., None]+gap*projx,
                                 df*py[..., None]+gap*projy, da), axis=-1)
        return result, InterfaceCache(partials, amplitude_shape, pol)

    def jvp(self, cache, dphi, damp):
        dphi = np.asarray(dphi).reshape(self.n*self.n)
        damp = np.broadcast_to(damp, (self.n, self.n)).ravel()
        direction = np.column_stack((dphi, self.gx @ dphi, self.gy @ dphi, damp))
        local = direction[self.parent].reshape(self.n*self.refine, self.n*self.refine, 4)
        dc = np.einsum('yxcp,yxp->yxc', cache.partials, local)
        return dc[:, :, 0] if cache.pol == 'TM' else dc

    def vjp(self, cache, weight):
        weight = np.asarray(weight).reshape(cache.partials.shape[:-1])
        local = np.einsum('yxcp,yxc->yxp', cache.partials, weight).reshape(-1, 4)
        total = np.zeros((self.n*self.n, 4))
        np.add.at(total, self.parent, local)
        gphi = total[:, 0] + self.gx.T @ total[:, 1] + self.gy.T @ total[:, 2]
        gamp = total[:, 3].sum() if cache.amplitude_shape == () else total[:, 3].reshape(self.n, self.n)
        return gphi.reshape(self.n, self.n), gamp

    def jacobian(self, cache):
        """Exact flattened CSR with phi first and amplitude second."""
        local = cache.partials.reshape(-1, 4)
        parent = np.repeat(self.parent, cache.partials.shape[2])
        count = np.arange(local.shape[0])
        shape = (len(count), self.n*self.n)
        scatter = coo_matrix((np.ones(len(count)), (count, parent)), shape=shape).tocsr()
        phi = diags(local[:, 0]) @ scatter + diags(local[:, 1]) @ scatter @ self.gx
        phi += diags(local[:, 2]) @ scatter @ self.gy
        if cache.amplitude_shape == ():
            amp = coo_matrix((local[:, 3], (count, np.zeros_like(count))), shape=(len(count), 1)).tocsr()
        else:
            amp = diags(local[:, 3]) @ scatter
        return hstack((phi, amp), format='csr')

    def material_field(self, phi, amplitude, diffuse=None):
        """Make a reusable physical epsilon decoder for independent fine-grid replay."""
        f, gx, gy = self._direction(phi)
        a = np.broadcast_to(np.asarray(amplitude, dtype=float), f.shape)
        if diffuse is None:
            diffuse = self.refine > 1
        if diffuse and self.ramp_width > 0:
            _, _, _, significant, _, width, offset, *_ = self._plane(f, gx, gy)
        else:
            long, short, _ = self._lengths(gx, gy)
            offset, _, _, _ = _plane_quantile(f, long, short)
            significant = long > 0
            width = None
        w, _, _ = self._blend(gx, gy)

        def evaluate(x, y):
            x, y = np.broadcast_arrays(x, y)
            sx = (x/self.side+.5)*self.n
            sy = (y/self.side+.5)*self.n
            ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
            valid = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
            ix, iy = ix.clip(0, self.n-1), iy.clip(0, self.n-1)
            amount = f[iy, ix]
            p = gx[iy, ix]*(sx-ix-.5) + gy[iy, ix]*(sy-iy-.5)
            margin = offset[iy, ix]-p
            cut = margin >= 0 if width is None else np.clip(.5+margin/width[iy, ix], 0., 1.)
            cut = np.where((amount == 0.) | (amount == 1.) | ~significant[iy, ix], amount, cut)
            if diffuse:
                mix = w[iy, ix]
                cut = amount + mix*(cut-amount)
            return 1. + np.where(valid, a[iy, ix]*cut, 0.)

        return evaluate

    def evaluate(self, phi, amplitude, x, y):
        return self.material_field(phi, amplitude)(x, y)
