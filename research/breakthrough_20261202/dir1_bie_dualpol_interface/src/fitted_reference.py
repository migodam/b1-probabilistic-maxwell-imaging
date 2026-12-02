"""Independent fitted P3 Helmholtz FEM with complex stretching and volume readout."""

from time import perf_counter, process_time

import numpy as np
from scipy.sparse.linalg import splu
from scipy.special import hankel1, h1vp, j0, j1, jv, jvp, y0, y1
from skfem import Basis, BilinearForm, ElementTriP3, MeshTri
from skfem.helpers import dot, grad
import triangle


@BilinearForm(dtype=complex)
def vacuum_form(u, v, w):
    return (w.sy / w.sx * grad(u)[0] * grad(v)[0]
            + w.sx / w.sy * grad(u)[1] * grad(v)[1]
            - w.k**2 * w.sx * w.sy * u * v)


@BilinearForm
def grad_form(u, v, w):
    return w.contrast * dot(grad(u), grad(v))


@BilinearForm
def mass_form(u, v, w):
    return w.contrast * u * v


def split_long_edges(points, max_edge):
    result = []
    for a, b in zip(points, np.roll(points, -1, axis=0), strict=True):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / max_edge)))
        result.extend(a + (b - a) * (np.arange(count) / count)[:, None])
    return np.asarray(result)


def fitted_mesh(geometry, k, elements_per_wave, margin, layer):
    wave = 2 * np.pi / k
    loops = geometry['loops']
    all_points = np.concatenate([np.asarray(loop['points']) for loop in loops])
    lo = np.min(all_points, axis=0) - margin * wave
    hi = np.max(all_points, axis=0) + margin * wave
    outer_lo, outer_hi = lo - layer * wave, hi + layer * wave
    outline = np.array([[outer_lo[0], outer_lo[1]], [outer_hi[0], outer_lo[1]],
                        [outer_hi[0], outer_hi[1]], [outer_lo[0], outer_hi[1]]])
    inner = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    h = wave / elements_per_wave
    vertices, segments = [], []
    regions = [[*(outer_lo + .37 * layer * wave), 1, .44 * h**2],
               [*(lo + .16 * margin * wave), 2, .44 * h**2]]
    for points in (outline, inner, *(np.asarray(loop['points']) for loop in loops)):
        contour = split_long_edges(points, 1.6 * h)
        start = len(vertices)
        ids = np.arange(start, start + len(contour))
        vertices.extend(contour)
        segments.extend(np.column_stack((ids, np.roll(ids, -1))))
    for j, loop in enumerate(loops):
        h_region = h / np.sqrt(float(loop['epsilon']))
        regions.append([*loop['seed'], 3 + j, .44 * h_region**2])
    triangulation = triangle.triangulate(dict(vertices=vertices, segments=segments, regions=regions),
                                         'pq27aA')
    triangles = triangulation['triangles']
    material_id = triangulation['triangle_attributes'].astype(int).ravel()
    if set(material_id) != set(range(1, 3 + len(loops))):
        raise ValueError('Constrained triangle regions do not match the specified nesting.')
    mesh = MeshTri(np.ascontiguousarray(triangulation['vertices'].T),
                   np.ascontiguousarray(triangles.T))
    return mesh, material_id, lo, hi


def read_volume(data, xyz, weights, receivers, k, polarization, normals=None):
    if normals is None:
        normals = receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
    result = np.zeros((data[0].shape[1], len(receivers)), dtype=complex)
    for start in range(0, len(xyz), 6000):
        where = slice(start, start + 6000)
        difference = receivers[:, None, :] - xyz[None, where, :]
        r = np.linalg.norm(difference, axis=2)
        direction = difference / r[..., None]
        kr = k * r
        zero = j0(kr) + 1j * y0(kr)
        if polarization == 'tm':
            g = .25j * zero * weights[None, where]
            result += (g @ data[0][where]).T
        else:
            prime = -.25j * k * (j1(kr) + 1j * y1(kr))
            second = -.25j * k**2 * zero - prime / r
            normal_part = np.einsum('rcj,rj->rc', direction, normals)
            hess_normal = ((second - prime / r) * normal_part)[..., None] * direction
            hess_normal += (prime / r)[..., None] * normals[:, None, :]
            kernel = (1j / k * weights[None, where])[..., None] * hess_normal
            result += (kernel[:, :, 0] @ data[0][where] + kernel[:, :, 1] @ data[1][where]).T
    return result


def sample_active_ports(basis, total, epsilon_active, receivers, k, pol):
    xyz = np.asarray(basis.global_coordinates())
    result = np.zeros((total.shape[1],len(receivers)),complex)
    for start in range(0,basis.nelems,320):
        block=slice(start,start+320)
        points=xyz[:,block,:].reshape(2,-1).T
        weights=basis.dx[block].ravel()
        coefs=total[basis.element_dofs[:,block]]
        parts=[item[0] for item in basis.basis]
        mat=epsilon_active[block]
        if pol=='tm':
            basis_values=np.stack([np.asarray(item)[block] for item in parts])
            value=np.einsum('leq,les->eqs',basis_values,coefs,optimize=True)
            data=((k**2 *(mat-1))[:,:,None]*value,)
        else:
            basis_gradients=np.stack([item.grad[:,block] for item in parts],axis=1)
            gradient=np.einsum('dleq,les->deqs',basis_gradients,coefs,optimize=True)
            data=(1-1/mat)[None,:,:,None]*gradient
        result += read_volume(tuple(term.reshape(-1,total.shape[1]) for term in data),
                              points,weights,receivers,k,pol)
    return result


def solve_fitted(geometry, k, directions, receivers, *, elements_per_wave=8.0,
                 margin=.45, layer=.72, damping=8.0):
    """Return scattered Ez and tangential E in arrays with sources first."""
    started_wall, started_cpu = perf_counter(), process_time()
    mesh, ids, lo, hi = fitted_mesh(geometry, k, elements_per_wave, margin, layer)
    basis = Basis(mesh, ElementTriP3(), intorder=7)
    xyz = np.asarray(basis.global_coordinates())
    depth = np.maximum(np.maximum(lo[:, None, None] - xyz, xyz - hi[:, None, None]), 0)
    sx, sy = 1 + 1j * damping * (depth / (layer * 2 * np.pi / k))**2
    vacuum = vacuum_form.assemble(basis, sx=sx, sy=sy, k=k)
    del xyz, depth, sx, sy
    epsilon = np.array([1., 1., 1., *[float(loop['epsilon']) for loop in geometry['loops']]])
    active = np.flatnonzero(epsilon[ids] != 1)
    active_basis = basis.with_elements(active)
    common = dict(triangles=int(mesh.nelements), dofs=int(basis.N),
                  elements_per_wave=elements_per_wave, quad_order=7, element_order=3,
                  sparse_ordering='COLAMD',
                  boundary_margin_waves=margin, pml_waves=layer, damping=damping,
                  bounds_inside_pml=[lo.tolist(), hi.tolist()])
    if len(active) == 0:
        zero = np.zeros((len(directions), len(receivers)), complex)
        return {'tm': zero.copy(), 'te': zero}, common | {'vacuum_exact': True}
    epsilon_active = epsilon[ids[active], None]
    delta_tm = mass_form.assemble(active_basis, contrast=np.broadcast_to(1 - epsilon_active,
                                                                          active_basis.dx.shape)) * k**2
    delta_te = grad_form.assemble(active_basis, contrast=np.broadcast_to(1 / epsilon_active - 1,
                                                                          active_basis.dx.shape))
    incident = np.exp(1j * k * (basis.doflocs.T @ directions.T))
    free = basis.complement_dofs(basis.get_dofs())
    ports, relative_residuals = {}, {}
    for pol, delta in (('tm', delta_tm), ('te', delta_te)):
        system = (vacuum + delta)[free][:, free].tocsc()
        rhs = -(delta @ incident)[free]
        factor = splu(system, permc_spec='COLAMD')
        scattered = factor.solve(rhs)
        relative_residuals[pol] = float(np.linalg.norm(system @ scattered - rhs) / np.linalg.norm(rhs))
        total = incident.copy()
        total[free] += scattered
        del system, scattered, factor, rhs
        ports[pol] = sample_active_ports(active_basis,total,epsilon_active,receivers,k,pol)
    return ports, common | dict(residual=relative_residuals,
                                wall=perf_counter()-started_wall, cpu=process_time()-started_cpu)


def cylinder_case(k, epsilon, radius, center, directions, receivers, pol):
    """Analytic complex plane-wave response with finite-radius displaced readout."""
    local = receivers - center
    distances = np.linalg.norm(local, axis=1)
    normal = receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
    radial = local / distances[:, None]
    azimuthal = np.column_stack((-radial[:, 1], radial[:, 0]))
    angle = np.arctan2(local[:, 1], local[:, 0])
    alphas = np.arctan2(directions[:, 1], directions[:, 0])
    last = int(np.ceil(k * radius * np.sqrt(epsilon))) + 26
    n = np.arange(-last, last + 1)
    q_inner = np.sqrt(epsilon) if pol == 'tm' else 1 / np.sqrt(epsilon)
    x, y = k * radius, k * radius * np.sqrt(epsilon)
    ci, di = jv(n, y), q_inner * jvp(n, y)
    cn = (di * jv(n, x) - ci * jvp(n, x)) / (ci * h1vp(n, x) - di * hankel1(n, x))
    amplitude = (1j)**n * cn * np.exp(-1j * alphas[:, None] * n[None, :])
    amplitude *= np.exp(1j * k * (directions @ center))[:, None]
    angular = np.exp(1j * n[:, None] * angle[None, :])
    response = hankel1(n[:, None], k * distances[None, :])
    if pol == 'te':
        grad_r = k * h1vp(n[:, None], k * distances[None, :])
        grad_t = 1j * n[:, None] * response / distances[None, :]
        response = -1j / k * (grad_r * np.sum(radial * normal, axis=1)
                              + grad_t * np.sum(azimuthal * normal, axis=1))
    return amplitude @ (angular * response)
