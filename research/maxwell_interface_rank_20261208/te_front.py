"""Two TE weak forms on one Cartesian P2 mother grid and one exterior Q2 trace."""

import numpy as np
from numpy.polynomial import Polynomial
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from te_setup import N, wave_solver
from te_cut_moments import scatter_local, cross
from te_shared_fitted import local_matrices, MIDPOINTS, split_cell

SIZE = 12
PHASE = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
SHAPE = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
DIRECTIONS = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
D_RADIUS = np.array([2, 2, 3, 3])
CELLS = np.stack(np.meshgrid(np.arange(N), np.arange(N)), axis=-1).reshape(-1, 2)
QUADS = CELLS[:, None, :] + SHAPE
TRIANGLES = QUADS[:, np.array([[0, 1, 2], [0, 2, 3]]), :].reshape(-1, 3, 2)
OWNERS = np.repeat(np.arange(N*N), 2)
CHI = np.eye(SIZE)[[5, 11]]
LOWER = np.tile([-.65, -.65, .019, .019, -np.pi/2, 0.], 2)
UPPER = np.tile([.65, .65, .53, .53, np.pi/2, 7.0], 2)


def line_parameters(p):
    normals, offsets, dn, db = [], [], [], []
    for ii, ki in enumerate(p.reshape(2, 6)):
        cx, cy, ax, ay, angle, _ = ki
        c, s = np.cos(angle), np.sin(angle)
        n = DIRECTIONS @ np.array([[c, s], [-s, c]])
        center = (np.array([cx, cy])+1) * N/2
        b = n @ center + np.array([ax, ax, ay, ay])*N/2
        jac_n = np.zeros((4, 2, SIZE))
        jac_b = np.zeros((4, SIZE))
        jac_n[:, :, ii*6+4] = n[:, ::-1] * [-1, 1]
        jac_b[:, ii*6:ii*6+2] = n*N/2
        jac_b[np.arange(4), ii*6+D_RADIUS] = N/2
        jac_b[:, ii*6+4] = jac_n[:, :, ii*6+4] @ center
        normals.append(n)
        offsets.append(b)
        dn.append(jac_n)
        db.append(jac_b)
    return tuple(np.concatenate(pieces) for pieces in (normals, offsets, dn, db))


def evaluate_shape(xy, p):
    n, b, *_ = line_parameters(p)
    signed = ((xy + 1) * (N/2)) @ n.T - b
    phases = (signed.reshape(*signed.shape[:-1], 2, 4) <= 0).all(axis=-1)
    return phases @ p[[5, 11]]


def connectivity(triangles):
    pts = np.concatenate((triangles, triangles[:, MIDPOINTS, :].mean(axis=2)), axis=1)
    _, first, remap = np.unique(pts.reshape(-1, 2).round(11), axis=0, return_index=True, return_inverse=True)
    return pts.reshape(-1, 2)[first], remap.reshape(len(triangles), 6)


def velocities(points, n, b, dn, db):
    line = abs(points @ n.T - b) < 4e-10
    grid = abs(points - points.round()) < 4e-10
    lhs = np.einsum("ki,ka,kb->iab", line.T, n, n, optimize=True)
    lhs[:, 0, 0] += grid[:, 0]
    lhs[:, 1, 1] += grid[:, 1]
    residual = line[:, :, None] * (db[None] - np.einsum("ia,kad->ikd", points, dn))
    rhs = np.einsum("ka,ikd->iad", n, residual)
    det = lhs[:, 0, 0]*lhs[:, 1, 1] - lhs[:, 0, 1]**2
    nonsingular = abs(det) > 1e-17
    tangent = np.zeros_like(rhs)
    tangent[nonsingular, 0] = ((lhs[nonsingular, 1, 1, None]*rhs[nonsingular, 0])
                               - (lhs[nonsingular, 0, 1, None]*rhs[nonsingular, 1])) / det[nonsingular, None]
    tangent[nonsingular, 1] = ((lhs[nonsingular, 0, 0, None]*rhs[nonsingular, 1])
                               - (lhs[nonsingular, 0, 1, None]*rhs[nonsingular, 0])) / det[nonsingular, None]
    if not nonsingular.all():
        for i in np.flatnonzero(~nonsingular):
            tangent[i] = np.linalg.pinv(lhs[i], hermitian=True, rcond=1e-12) @ rhs[i]
    return tangent


class Geometry:
    def __init__(self, parameters, tangent, audit_polygons=None):
        if audit_polygons is None:
            normals, offsets, dn, db = line_parameters(parameters)
        else:
            if tangent or len(audit_polygons) > 2:
                raise ValueError("Independent polygon audit uses up to two phases and does not move the mesh")
            from te_shared_fitted import lines_for
            normals, offsets = (np.array(column) for column in zip(*lines_for(audit_polygons, 2/N, 2), strict=True))
        signed = QUADS @ normals.T - offsets
        cut = ((signed.min(axis=1) < -1e-12) & (signed.max(axis=1) > 1e-12)).any(axis=1)
        triangles = [TRIANGLES[~cut[OWNERS]]]
        owner = [OWNERS[~cut[OWNERS]]]
        for ii in np.flatnonzero(cut):
            pieces = split_cell(*CELLS[ii], tuple(zip(normals, offsets, strict=True)))
            # The order inherited from polygon clipping fixes the fan anchor.
            # Reselecting the best triangle would make the map jump when two
            # diagonals have equal quality, even without a cut-topology change.
            local = [np.array([piece[0], a, b]) for piece in pieces for a, b in
                     zip(piece[1:-1], piece[2:], strict=True)
                     if abs(cross(a-piece[0], b-piece[0])) > 1e-13]
            triangles.append(np.asarray(local))
            owner.append(np.full(len(local), ii, int))
        self.triangles = np.concatenate(triangles)
        self.owner = np.concatenate(owner)
        midpoint = self.triangles.mean(axis=1)
        if audit_polygons is None:
            phases = (midpoint @ normals.T <= offsets).reshape(-1, 2, 4).all(axis=-1)
            self.phase = phases @ np.array([1, 2])
        else:
            from materials import polygon_mask
            x, y = (midpoint*2/N-1).T
            self.phase = sum(2**i * polygon_mask(x, y, p) for i, p in enumerate(audit_polygons))
        base = self.triangles[:, 1:] - self.triangles[:, :1]
        determinant = cross(base[:, 0], base[:, 1])
        area = abs(determinant)/2
        self.coverage = np.zeros((N*N, 4))
        np.add.at(self.coverage, (self.owner, self.phase), area)
        self.points, self.connect = connectivity(self.triangles)
        self.velocity = None
        if tangent:
            used, inv = np.unique(self.connect[:, :3], return_inverse=True)
            vx = velocities(self.points[used], normals, offsets, dn, db)[inv].reshape(-1, 3, 2, SIZE)
            self.velocity = np.zeros((*self.points.shape, SIZE))
            self.velocity[self.connect.flatten()] = np.concatenate(
                (vx, vx[:, MIDPOINTS].mean(axis=2)), axis=1).reshape(-1, 2, SIZE)
            self.vx = vx
            dbasis = vx[:, 1:] - vx[:, :1]
            a = cross(dbasis[:, 0].transpose(0, 2, 1), base[:, None, 1])
            a += cross(base[:, None, 0], dbasis[:, 1].transpose(0, 2, 1))
            darea = .5*np.sign(determinant)[:, None]*a
            self.dcoverage = np.zeros((N*N, 4, SIZE))
            np.add.at(self.dcoverage, (self.owner, self.phase), darea)
        self.mass, self.stiffness, *_ = local_matrices(self.triangles)


def polynomials(nodes, coordinate):
    shifted = nodes-coordinate
    funcs = [Polynomial.fromroots(np.delete(shifted, i)) for i in range(len(shifted))]
    norm = np.array([p(x) for p, x in zip(funcs, shifted, strict=True)])
    return np.array([p(0) for p in funcs])/norm, np.array([p.deriv()(0) for p in funcs])/norm


def local_exterior_receiver(wave, xy, polar):
    n = len(wave.axis)
    result = np.zeros((len(xy), n*n), dtype=complex)
    for ii, (point, direction) in enumerate(zip(xy, polar, strict=True)):
        normal = np.argmax(abs(point))
        ids = []
        basis = []
        for j, p in enumerate(point):
            allowed = np.arange(1, n-1)
            if j == normal:
                allowed = allowed[(wave.axis[allowed]*np.sign(p)) >= wave.side/2-1e-10]
            nearest = allowed[np.argsort(abs(wave.axis[allowed]-p))[:5]]
            idx = np.sort(nearest)
            ids.append(idx)
            basis.append(polynomials(wave.axis[idx], p))
        (vx, dx), (vy, dy) = basis
        pattern = (1j/wave.k) * (direction[0]*dy[:,None]*vx[None,:] - direction[1]*vy[:,None]*dx[None,:])
        flat = ids[1][:,None]*n + ids[0][None,:]
        result[ii, flat.ravel()] = pattern.ravel()
    return result[:, wave.active]


class Exterior:
    def __init__(self, group):
        from te_setup import receivers

        self.wave = wave = wave_solver(group)
        wave.receiver = local_exterior_receiver(wave, *receivers(group[2]))
        m = np.array([[4., 2., -1.], [2., 16., 2.], [-1., 2., 4.]])/30
        uniform = wave.integrals[0, :2].sum(axis=0) + wave.k**2*wave.h**2*np.kron(m, m)
        subtract = scatter_local(wave, np.broadcast_to(uniform, (N*N, 9, 9)))
        a = wave.vacuum - subtract[wave.active][:, wave.active].tocsc()
        j, i = wave.active // len(wave.axis), wave.active % len(wave.axis)
        ext = (abs(wave.axis[i]) >= 1.-1e-12) | (abs(wave.axis[j]) >= 1.-1e-12)
        outside = np.flatnonzero(ext)
        self.active = wave.active[outside]
        self.mapping = np.full(wave.shape[0], -1, int)
        self.mapping[self.active] = np.arange(len(outside))
        self.matrix = a[outside][:, outside].tocoo()
        self.recv = wave.receiver[:, outside]
        assert np.linalg.norm(wave.receiver[:, ~ext]) == 0.
        self.inc = wave.incident[self.active]
        self.n_outer = len(outside)
        self.cos = np.vstack((np.cos(group[1]), np.sin(group[1])))
        self.wave_count = len(group[1])
        self.receiver_count = len(group[2])
        self.counter = {"factorizations": 0, "primal_rhs": 0, "transpose_rhs": 0, "active_unknowns_max": 0,
                        "max_state_residual": 0.}

    def projection(self, points, velocity=None):
        roi = (points > 1e-10).all(axis=1) & (points < N-1e-10).all(axis=1)
        inside, boundary = np.flatnonzero(roi), np.flatnonzero(~roi)
        xy = points[boundary]
        side = np.argmin(np.minimum(xy, N-xy), axis=1)
        along = 1-side
        edge = np.rint(xy[np.arange(len(xy)), side]).astype(int)
        walking_position = xy[np.arange(len(xy)), along]
        walking = np.floor(walking_position+1e-10).astype(int).clip(0,N-1)
        t = (walking_position-walking).clip(0,1)
        cell = np.empty_like(xy, dtype=int)
        cell[np.arange(len(xy)), side] = np.minimum(edge,N-1)
        cell[np.arange(len(xy)), along] = walking
        nodes = self.wave.elements[cell[:,1]*N+cell[:,0]].reshape(-1,3,3)
        index = (edge == N).astype(int)*2
        node_indices = np.where(side[:,None] == 0, nodes[np.arange(len(xy)),:,index],
                                nodes[np.arange(len(xy)),index,:])
        raw_rows = np.repeat(boundary,3)
        raw_cols = self.mapping[node_indices.ravel()]
        shape = (len(points), self.n_outer+len(inside))
        if velocity is None:
            values = np.stack(((2*t-1)*(t-1), 4*t*(1-t), t*(2*t-1)), axis=-1)
            full = coo_matrix((np.r_[np.ones(len(inside)),values.ravel()],
                              (np.r_[inside,raw_rows],np.r_[self.n_outer+np.arange(len(inside)),raw_cols])),
                              shape=shape).tocsr()
            return full, None
        d = np.stack((4*t-3,4-8*t,4*t-1),axis=-1)
        v = velocity[boundary,along]
        return None, coo_matrix(((d*v[:,None]).ravel(),(raw_rows,raw_cols)),shape=shape).tocsr()

    def assemble(self, model, p, fitted, jacobian):
        wave = self.wave
        phase_chi = PHASE @ p[[5, 11]]
        phase_jac = PHASE @ CHI
        if fitted:
            tris, points, connect = model.triangles, model.points, model.connect
            mass, stiff = model.mass, model.stiffness
            contrast = phase_chi[model.phase]
            dcontrast = phase_jac[model.phase]
        else:
            tris, points, connect = PLAIN
            mass, stiff = PLAIN_MATRIX
            contrast = model.coverage @ phase_chi
            if jacobian:
                dcontrast = np.einsum("ipk,p->ik", model.dcoverage, phase_chi) + model.coverage @ phase_jac
                dcontrast = dcontrast[OWNERS]
            contrast = contrast[OWNERS]

        projection, _ = self.projection(points)
        roi = (points > 1e-10).all(axis=1) & (points < N-1e-10).all(axis=1)
        source_outer = np.zeros((projection.shape[1], self.wave_count), complex)
        source_outer[:self.n_outer] = self.inc
        inc = np.exp(1j * wave.k * ((points*wave.h - 1) @ self.cos))
        inc[~roi] = (projection @ source_outer)[~roi]
        inv = 1/(1+contrast)
        mass = mass * (wave.k*wave.h)**2
        f = mass - inv[:, None, None]*stiff
        d = (1-inv)[:, None, None]*stiff
        layout = (len(tris), 6, 6)
        rows = np.broadcast_to(connect[:, :, None], layout).ravel()
        cols = np.broadcast_to(connect[:, None, :], layout).ravel()
        local_matrix = coo_matrix((f.ravel(), (rows, cols)), shape=(len(points),)*2).tocsr()
        external = coo_matrix((self.matrix.data, (self.matrix.row, self.matrix.col)),
                              shape=(projection.shape[1],)*2)
        matrix = external + (projection.T @ (local_matrix @ projection)).tocsc()
        # Element assembly and projection use only the support of the contrast.
        incident = inc[connect]
        weighted_incident = d @ incident
        local_rhs = np.zeros_like(inc)
        np.add.at(local_rhs, connect, weighted_incident)
        rhs = -projection.T @ local_rhs
        lu = splu(matrix.tocsc())
        state = lu.solve(np.asfortranarray(rhs))
        self.counter["factorizations"] += 1
        self.counter["primal_rhs"] += self.wave_count
        self.counter["active_unknowns_max"] = max(self.counter["active_unknowns_max"], matrix.shape[0])
        wave_residual = np.linalg.norm(matrix @ state-rhs,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1e-30)
        self.counter["max_state_residual"] = max(self.counter["max_state_residual"], float(wave_residual.max()))
        y = self.recv @ state[:self.n_outer]
        if not jacobian:
            return y, None

        ports = np.zeros((matrix.shape[0], self.receiver_count), complex)
        ports[:self.n_outer] = self.recv.T
        dual = lu.solve(np.asfortranarray(ports), trans="T")
        self.counter["transpose_rhs"] += self.receiver_count
        physical_state = (projection @ state)[connect]
        physical_dual = (projection @ dual)[connect]
        local_total = physical_state + incident
        derivative = -np.einsum("tir,tis,tk->rsk", physical_dual, stiff @ local_total,
                                dcontrast * inv[:, None]**2, optimize=True)
        if fitted:
            physical_load = weighted_incident + f @ physical_state
            moving = np.flatnonzero(np.any(abs(model.vx[:, :, :, [0,1,2,3,4,6,7,8,9,10]]) > 1e-15, axis=(1,2,3)))
            for k in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10):
                vel = model.velocity[:, :, k]
                _, _, dm, dk = local_matrices(tris[moving], model.vx[moving, :, :, k], derivative=True)
                dm *= (wave.k*wave.h)**2
                _, dotP = self.projection(points, vel)
                dinc = 1j*wave.k*wave.h*(vel @ self.cos)*inc
                dinc[~roi] = (dotP @ source_outer)[~roi]
                changed_state = (dotP @ state)[connect]
                changed_dual = (dotP @ dual)[connect]
                term = ((1-inv[moving, None, None])*dk) @ incident[moving]
                term += (dm - inv[moving,None,None]*dk) @ physical_state[moving]
                derivative[...,k] -= np.einsum("tir,tis->rs", physical_dual[moving], term)
                derivative[...,k] -= np.einsum("tir,tis->rs", physical_dual, d @ dinc[connect] + f @ changed_state)
                derivative[...,k] -= np.einsum("tir,tis->rs", changed_dual, physical_load)
        return y, derivative


PLAIN = (TRIANGLES, *connectivity(TRIANGLES))
PLAIN_MATRIX = local_matrices(TRIANGLES)[:2]
