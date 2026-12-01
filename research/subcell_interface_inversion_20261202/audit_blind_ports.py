"""Replay the three TE diagnostic materials and controls with a second flux assembly."""

import json
from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from audit_blind_decision import CONTROLS, HERE, METHOD, OLD, RUN, material, read
from audit_projection_split import Fine


def face_weight(fine, decode):
    """Average inverse series permittivity across the physical transverse face."""
    nodes = np.flatnonzero(abs(fine.axis) <= 1.03)
    midpoints = np.flatnonzero(abs(fine.mid) <= 1.03)
    transverse = fine.axis[nodes, None]
    longitudinal = fine.mid[None, midpoints]
    width = fine.width[nodes, None]
    pitch = fine.step[None, midpoints]
    offset = (np.arange(8)[::-1] + .5) / 8 - .5
    ex = np.zeros((len(nodes), len(midpoints)))
    ny = np.zeros_like(ex)
    for v in offset:
        y = transverse + v * width
        eps_x = np.zeros_like(ex)
        eps_y = np.zeros_like(ex)
        for u in offset:
            x = longitudinal + u * pitch
            eps_x += 1 + decode(x, y)
            eps_y += 1 + decode(y, x)
        ex += 1 / eps_x
        ny += 1 / eps_y
    east = np.ones((fine.n, fine.n - 1))
    north = np.ones((fine.n - 1, fine.n))
    east[np.ix_(nodes, midpoints)] = ex
    north[np.ix_(midpoints, nodes)] = ny.T
    return east, north


def pixel_face_weight(fine, values):
    """Integrate each pulse exactly from differences of its 1-D primitive."""
    n = round(len(values)**.5)
    width = 2 / n
    starting = -1 + np.arange(n)*width

    def averages(boundaries):
        primitive = np.clip(boundaries[:,None] - starting, 0., width)
        return np.diff(primitive,axis=0)/np.diff(boundaries)[:,None]

    longitudinal = averages(fine.axis)
    transverse = averages(np.r_[fine.axis[0], fine.mid, fine.axis[-1]])
    cell = values.reshape(n,n)

    def orientation(chart):
        eps = 1 + np.einsum('ik,jk->ij',chart,longitudinal)
        return 1 + np.einsum('ri,ij->rj',transverse,1/eps-1)

    return orientation(cell), orientation(cell.T).T


def cardinal_ports(fine, sca, xy, polarization):
    """Receiver cubic via independent 1-D cardinal interpolants and derivatives."""
    cardinal = make_interp_spline(fine.axis, np.eye(fine.n), k=3)
    result = []
    for (x, y), (px, py) in zip(xy, polarization, strict=True):
        wx, wy = cardinal(x), cardinal(y)
        dx, dy = cardinal(x, nu=1), cardinal(y, nu=1)
        ix = np.flatnonzero((abs(wx) + abs(dx)) > 1e-16)
        iy = np.flatnonzero((abs(wy) + abs(dy)) > 1e-16)
        local = sca[iy[:, None], ix[None, :]]
        weight = px * np.outer(dy[iy], wx[ix]) - py * np.outer(wy[iy], dx[ix])
        result.append((1j/fine.k) * np.einsum('ij,ijs->s', weight, local))
    return np.array(result)


def five_diagonal(fine, ex, ny, theta, rx_xy, rx_pol):
    stretched_width = fine.width * fine.stretch_node
    conductance = np.multiply.outer(stretched_width, 1 / (fine.step*fine.stretch_edge))
    east = conductance * ex
    north = conductance.T * ny
    mass = fine.k**2 * np.outer(stretched_width, stretched_width)
    diagonal = (mass[1:-1, 1:-1] - east[1:-1, :-1] - east[1:-1, 1:]
                - north[:-1, 1:-1] - north[1:, 1:-1])
    width = diagonal.shape[0]
    horizontal = np.zeros_like(diagonal)
    horizontal[:, :-1] = east[1:-1, 1:-1]
    horizontal = horizontal.ravel()[:-1]
    vertical = north[1:-1, 1:-1].ravel()
    matrix = diags((vertical, horizontal, diagonal.ravel(), horizontal, vertical),
                   (-width, -1, 0, 1, width), format='csc')

    plane = np.exp(1j*fine.k*(fine.axis[None, :, None]*np.cos(theta)
                              + fine.axis[:, None, None]*np.sin(theta)))
    qx = (conductance*(ex-1))[:, :, None] * np.diff(plane, axis=1)
    qy = (conductance.T*(ny-1))[:, :, None] * np.diff(plane, axis=0)
    rhs = -(qx[1:-1, 1:] - qx[1:-1, :-1] + qy[1:, 1:-1] - qy[:-1, 1:-1])
    rhs = rhs.reshape(-1, len(theta))
    # Alternative ordering gives a separate factorization from the reference COLAMD solve.
    lu = splu(matrix, permc_spec='MMD_AT_PLUS_A')
    inner = lu.solve(np.asfortranarray(rhs))
    error = np.linalg.norm(matrix@inner-rhs, axis=0) / np.maximum(np.linalg.norm(rhs,axis=0),1e-300)
    scattered = np.zeros_like(plane)
    scattered[1:-1, 1:-1] = inner.reshape(width, width, -1)
    return cardinal_ports(fine, scattered, rx_xy, rx_pol), float(error.max()), int(matrix.shape[0])


def main():
    index = read(RUN/'private/observation_index.json')
    fine = Fine(109)
    summary, archive = {}, {}
    for alias, case in index.items():
        shape = case['shape']
        if case['pol'] != 'TE' or shape not in ('shell', 'corner_gap', 'sparse'):
            continue
        summary[shape] = {}
        for method in (METHOD, *CONTROLS):
            stem = RUN/'online'/alias/f'{method}__born.json'
            selected = read(stem)['choices']['wall']['45.0']
            if selected is None:
                summary[shape][method] = dict(alias=alias, selected=None)
                continue
            wall, cpu = perf_counter(), process_time()
            with np.load(stem.with_suffix('.npz')) as pack, np.load(OLD/'offline'/f"{case['id']}.npz") as original:
                q = pack['audit_parameters'][selected]
                if method.startswith('subcell'):
                    ex, ny = face_weight(fine, material(q, method))
                else:
                    ex, ny = pixel_face_weight(fine, q)
                result, residual, unknowns = five_diagonal(fine, ex, ny, original['theta'],
                                                           original['rx_xy'], original['rx_pol'])
                block = np.ix_(original['rx_out'], original['tx_out'])
                true = original['clean']
                summary[shape][method] = dict(alias=alias,selected=selected, unknowns=unknowns, residual=residual,
                                             both=float(np.linalg.norm((result-true)[block])/np.linalg.norm(true[block])),
                                             offline_wall_s=perf_counter()-wall, offline_cpu_s=process_time()-cpu)
                assert np.isfinite(result).all() and residual < 1e-8
                archive[f'{shape}__{method}'] = result
            print(shape, method, summary[shape][method], flush=True)
    np.savez_compressed(HERE/'evidence/astra_blind_ports.npz', **archive)
    (HERE/'evidence/astra_blind_ports.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
