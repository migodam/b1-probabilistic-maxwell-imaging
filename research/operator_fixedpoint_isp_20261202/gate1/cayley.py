"""Cayley updates with exact-background graph and native masked port balls."""
from collections import defaultdict
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import brentq

from exact import dense_block, norm2


class Background:
    """Normal graph operator in J coordinates. No material enters the factor."""
    def __init__(self, port, gamma, timer):
        self.port, self.gamma, self.timer = port, gamma, timer
        n = len(port.B)
        self.factor = None
        if n <= 3600:
            green = dense_block(port.volume.kernel, port.shape, np.arange(n))
            timer.check()
            normal = 2 * (green.conj().T @ green)
            normal.flat[::n+1] += 2 * gamma ** 2
            del green
            self.factor = cho_factor(normal, overwrite_a=True, check_finite=False)
            timer.counts["fixed_graph_cholesky"] += 1
        timer.check()

    def normal(self, vec):
        v = self.port.volume
        self.timer.counts["fixed_graph_fft_columns"] += 2 * vec.shape[1]
        return 2 * (v.adjoint(v.apply(vec)) + self.gamma ** 2 * vec)

    def solve(self, rhs):
        self.timer.check()
        if self.factor is not None:
            self.timer.counts["fixed_graph_cholesky_rhs"] += rhs.shape[1]
            x = cho_solve(self.factor, rhs, check_finite=False)
            self.timer.check()
            return x
        # Independent columns are vectorized. Each full original normal
        # residual is then certified, including when the recurrence stagnates.
        dst = np.empty_like(rhs)
        for start in range(0, rhs.shape[1], 12):
            sl = slice(start, start+12)
            b = rhs[:, sl]
            x = np.zeros_like(b)
            r = b.copy()
            p = r.copy()
            rr = np.sum(abs(r)**2, axis=0)
            scale = np.maximum(np.sqrt(rr), 1e-30)
            for _ in range(400):
                if np.all(rr <= (2e-11 * scale)**2):
                    break
                self.timer.check()
                ap = self.normal(p)
                curvature = np.sum((p.conj()*ap).real, axis=0)
                alpha = np.divide(rr, curvature, out=np.zeros_like(rr), where=curvature>0)
                x += p * alpha
                r -= ap * alpha
                new_rr = np.sum(abs(r)**2, axis=0)
                p = r + p*np.divide(new_rr, rr, out=np.zeros_like(rr), where=rr>0)
                rr = new_rr
            resid = np.linalg.norm(self.normal(x)-b, axis=0)/scale
            if np.max(resid) > 1e-9:
                raise ArithmeticError(f"Fixed original normal solve residual {np.max(resid):.3g}")
            dst[:, sl] = x
        return dst

    def channels(self, current):
        total = self.port.B + self.port.volume.apply(current)
        return total + 1j*self.gamma*current, total - 1j*self.gamma*current

    def graph_projection(self, minus, plus):
        total = minus + plus - 2*self.port.B
        rhs = self.port.volume.adjoint(total) - 1j*self.gamma*(minus - plus)
        return self.solve(rhs)


class PortBall:
    def __init__(self, background, timer):
        self.background = background
        self.port = background.port
        self.radius = self.port.delta
        self.groups = []
        index = defaultdict(list)
        for s, mask in enumerate(self.port.mask.T):
            index[mask.tobytes()].append(s)
        q = background.solve(self.port.S.conj().T.copy())
        for sources in index.values():
            timer.check()
            sources = np.array(sources, dtype=int)
            rows = np.flatnonzero(self.port.mask[:, sources[0]])
            lift = q[:, rows]
            gram = self.port.S[rows] @ lift
            eig, vectors = eigh(0.5 * (gram + gram.conj().T), check_finite=False)
            cutoff = max(64 * np.finfo(float).eps * eig.max(), 1e-30)
            eig = np.where(eig > cutoff, eig, 0)
            self.groups.append((sources, rows, lift @ vectors, eig, vectors))
        self.timer = timer

    def project(self, x, y):
        self.timer.check()
        graph_j = self.background.graph_projection(x, y)
        r = self.port.receive(graph_j) - self.port.Y
        if norm2(r) <= self.radius ** 2:
            return self.background.channels(graph_j)
        projected = []
        for sources, rows, lift, eig, vectors in self.groups:
            coords = vectors.conj().T @ r[np.ix_(rows, sources)]
            projected.append((sources, lift, eig, coords))

        def error(t):
            return sum(norm2(coords/(1+t*eig[:, None])) for _,_,eig,coords in projected)

        target = self.radius ** 2
        floor = sum(norm2(coords[eig==0]) for _,_,eig,coords in projected)
        self.timer.counts["masked_ball_projections"] += 1
        tolerance = 1e-6 * max(self.radius, 1e-15)
        if self.radius == 0:
            tolerance = 1e-10 * np.sqrt(self.port.scale)
            if floor > tolerance ** 2:
                raise ArithmeticError("Native masked port equality is inconsistent")
            inverse_eta = 0.
        else:
            if floor > target * (1 + 1e-9):
                raise ArithmeticError("Native masked port ball unreachable at numerical rank")
            eta_max = 1. / max(max(float(eig.max()) for _,_,eig,_ in projected), 1e-30)
            while error(eta_max) > target and eta_max < 1e22:
                self.timer.check()
                eta_max *= 4
            if error(eta_max) > target:
                raise ArithmeticError("Port-ball multiplier exceeded bracket")
            eta = brentq(lambda eta: error(eta)-target, 0., eta_max, xtol=1e-13, rtol=1e-13)
            inverse_eta = 1. / max(eta, 1e-30)
        for sources, lift, eig, coords in projected:
            multiplier = np.divide(1, inverse_eta+eig, out=np.zeros_like(eig), where=eig>0)
            graph_j[:, sources] -= lift @ (multiplier[:, None] * coords)
        defect = np.sqrt(norm2(self.port.receive(graph_j)-self.port.Y)) - self.radius
        if abs(defect) > tolerance:
            raise ArithmeticError(f"Port-ball residual mismatch {defect}")
        self.timer.counts["ball_solver_certifications"] += 1
        return self.background.channels(graph_j)


def material_for(channels, ports, gamma, *, graph_metric):
    """Global per-pixel minimizer on the compact shared material arc."""
    upper = ports[0].upper
    z = ports[0].z
    if not all(op.z == z and np.array_equal(upper, op.upper) for op in ports):
        raise ValueError("A shared fixed-loss material law and box are required")
    d = gamma ** 2 * abs(z) ** 2
    b = 0. if graph_metric else 2 * gamma * z.imag
    a0, a1, a2 = (np.zeros_like(upper) for _ in range(3))
    for (minus, plus), op in zip(channels, ports, strict=True):
        u = minus - plus
        v = -1j * gamma * z * (minus + plus)
        weight = 1. if graph_metric else 1./max(norm2(op.B), 1e-30)
        a0 += weight * np.sum(abs(u)**2, axis=1)
        a1 += 2*weight * np.sum((u.conj()*v).real, axis=1)
        a2 += weight * np.sum(abs(v)**2, axis=1)
    c0 = a1 - b*a0
    c1 = 2*(a2 - d*a0)
    c2 = b*a2 - d*a1
    discriminant = c1**2 - 4*c0*c2
    q = -.5*(c1 + np.copysign(np.sqrt(np.maximum(discriminant, 0)), c1))
    r1 = np.divide(q, c2, out=np.zeros_like(q), where=(c2 != 0) & (discriminant >= 0))
    r2 = np.divide(c0, q, out=np.zeros_like(q), where=(q != 0) & (discriminant >= 0))
    candidates = np.clip(np.array([np.zeros_like(upper), upper, r1, r2]), 0, upper)
    costs = (a0 + candidates*(a1 + candidates*a2))/(1 + candidates*(b + d*candidates))
    return np.take_along_axis(candidates, np.argmin(costs, axis=0)[None, :], axis=0)[0]


def multiplier(material, port, gamma):
    ip = 1j * gamma * port.z * material[:, None]
    return (1+ip)/(1-ip)


def material_projection(channels, ports, gamma, *, with_projection):
    material = material_for(channels, ports, gamma, graph_metric=True)
    answer = []
    if with_projection:
        for (minus, plus), op in zip(channels, ports, strict=True):
            s = multiplier(material, op, gamma)
            y = (s.conj()*minus + plus)/(1.+abs(s)**2)
            answer.append((s*y, y))
    return material, answer


def run_rrr(ports, timer, monitor, gamma, relaxation=.8):
    graph = [Background(op, gamma, timer) for op in ports]
    balls = [PortBall(bg, timer) for bg in graph]
    state = [(op.B.copy(), op.B.copy()) for op in ports]
    material = np.zeros_like(ports[0].upper)
    for step in range(1, 301):
        timer.check()
        projected = [bp.project(*waves) for bp, waves in zip(balls, state, strict=True)]
        reflected = [(2*ax-x, 2*ay-y) for (ax,ay),(x,y) in zip(projected,state,strict=True)]
        _, second = material_projection(reflected, ports, gamma, with_projection=True)
        state = [(x+relaxation*(bx-ax), y+relaxation*(by-ay))
                 for (x,y),(ax,ay),(bx,by) in zip(state,projected,second,strict=True)]
        timer.counts["inverse_updates"] += 1
        if step % 4 == 0 or step == 1:
            material, _ = material_projection(projected, ports, gamma, with_projection=False)
            monitor.audit(material, step, "RRR_material_shadow")
    return material


def run_cie(ports, timer, monitor, gamma):
    graph = [Background(op, gamma, timer) for op in ports]
    current = [np.zeros_like(op.B) for op in ports]
    material = np.zeros_like(ports[0].upper)
    for step in range(1, 301):
        timer.check()
        waves = [bg.channels(j) for bg,j in zip(graph,current,strict=True)]
        material = material_for(waves, ports, gamma, graph_metric=False)
        for i, (op, bg, j, (x,y)) in enumerate(zip(ports, graph, current, waves, strict=True)):
            s = multiplier(material, op, gamma)
            r = x - s*y
            at = op.volume.adjoint(r-s.conj()*r) - 1j*gamma*(r+s.conj()*r)
            predicted_error = op.receive(j) - op.Y
            wn = max(norm2(op.B), 1e-30)
            g = at/wn + op.back(predicted_error)/op.scale
            d = bg.solve(-g)
            gd = op.volume.apply(d)
            d_state = gd + 1j*gamma*d - s*(gd - 1j*gamma*d)
            d_data = op.receive(d)
            p = norm2(d_state)/wn + norm2(d_data)/op.scale
            if p > 1e-30:
                current[i] = j - d * (np.vdot(d,g).real/p)
        timer.counts["inverse_updates"] += 1
        if step % 4 == 0 or step == 1:
            monitor.audit(material, step, "Cayley-CIE_phase_readout")
    return material
