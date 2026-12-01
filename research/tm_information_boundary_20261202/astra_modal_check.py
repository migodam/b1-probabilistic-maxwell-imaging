"""Independent continuous scalar TM modal solution for a centered two-layer cylinder."""
from __future__ import annotations
import numpy as np
from scipy.special import hankel1, h1vp, jv, jvp, yv, yvp


def cylinder_field(k, outer_radius, shell_contrast, rx_radius, angles_rx, angles_tx,
                   inner_radius=0., core_contrast=0., incident_sign=1, max_order=None):
    """Return scattered Ez for exp(sign*i*k*direction.x); outgoing Hankel, unit mu."""
    shell_k = k * np.sqrt(1 + shell_contrast + 0j)
    core_k = k * np.sqrt(1 + core_contrast + 0j)
    if max_order is None:
        max_order = int(np.ceil(max(k, abs(shell_k), abs(core_k)) * outer_radius)) + 24
    angles = np.asarray(angles_rx)[:, None] - np.asarray(angles_tx)[None, :]
    field = np.zeros_like(angles, complex)
    for m in range(max_order + 1):
        # Only positive orders are needed after combining +/-m using cosine.
        ji = jv(m, shell_k * outer_radius)
        dji = shell_k * jvp(m, shell_k * outer_radius)
        if inner_radius:
            inner = core_k * inner_radius
            layer = shell_k * inner_radius
            c, dc = jv(m, inner), core_k * jvp(m, inner)
            ratio = ((dc * jv(m, layer) - c * shell_k * jvp(m, layer)) /
                     (c * shell_k * yvp(m, layer) - dc * yv(m, layer)))
            ji += ratio * yv(m, shell_k * outer_radius)
            dji += ratio * shell_k * yvp(m, shell_k * outer_radius)
        ka = k * outer_radius
        b = (jv(m, ka) * dji - k * jvp(m, ka) * ji) / (k * h1vp(m, ka) * ji - hankel1(m, ka) * dji)
        field += (1 if m == 0 else 2) * (incident_sign * 1j)**m * b * hankel1(m, k * rx_radius) * np.cos(m * angles)
    return field


def relative(left, right):
    return float(np.linalg.norm(left - right) / np.linalg.norm(right))


def run():
    import csv
    import json
    from pathlib import Path
    from time import process_time, perf_counter
    from physics import TMOperator

    root = Path(__file__).resolve().parent
    cpu, wall = process_time(), perf_counter()
    angles = (np.arange(80)+.5)*2*np.pi/80 - np.pi
    rx = np.arange(16)*2*np.pi/16
    grids, pairs = [], []
    controls = []
    samples = {}
    for size in (1, 2.5, 4, 6):
        k = 2*np.pi*size
        params = dict(k=k, outer_radius=.5, shell_contrast=2+.1j, rx_radius=.9,
                      angles_rx=angles, angles_tx=angles, inner_radius=.34, incident_sign=-1)
        base = cylinder_field(**params).T
        alternative = cylinder_field(**params, core_contrast=.5+.025j).T
        samples[f'tm01_{size}_reference'] = base
        samples[f'tm01_{size}_core05'] = alternative
        for aperture in (360, 180, 90):
            mask = np.ix_(abs(angles) < aperture*np.pi/360, abs(angles) < aperture*np.pi/360)
            y0, y1 = base[mask], alternative[mask]
            diff = np.linalg.norm(y0-y1)
            n0, n1 = np.linalg.norm(y0), np.linalg.norm(y1)
            # The weighted center equalizes the two relative residuals.
            center = (n1*y0+n0*y1)/(n0+n1)
            pairs.append(dict(size=size,aperture=aperture,core_delta=.5,core_radius=.34,
                              relative_to_empty_core=diff/n0,
                              threshold_common_abs_radius_relative_to_empty_core=diff/(2*n0),
                              threshold_common_relative_radius=diff/(n0+n1),
                              residual_at_center_0=np.linalg.norm(center-y0)/n0,
                              residual_at_center_1=np.linalg.norm(center-y1)/n1))
        params['angles_rx'], params['angles_tx'] = rx, np.array([0.])
        exact = cylinder_field(**params).T
        for grid in (28, 48, 72):
            op = TMOperator(grid, 1.2, k, [0.], rx, .9, .05, quadrature='square', receiver_order=4)
            m = np.zeros(op.n)
            sub = ((np.arange(12)+.5)/12-.5)*op.h
            for x in sub:
                for y in sub:
                    r = np.hypot(op.centers[:,0]+x, op.centers[:,1]+y)
                    m += 2*((r>=.34)&(r<=.5))/(len(sub)**2)
            state = op.state(m, need_rx=False)
            grids.append(dict(size=size,grid=grid,continuous_scalloped_shell_rel=relative(state.data,exact),
                              discrete_equation_rel=state.linear_error,
                              min_internal_samples_per_lambda=1/(size*op.h*np.sqrt(3))))
        simple = {**params,'inner_radius':0, 'shell_contrast':1.5+.075j}
        f = cylinder_field(**simple)
        self_split = cylinder_field(**{**simple, 'inner_radius':.17, 'core_contrast':1.5+.075j})
        vacuum = cylinder_field(**{**simple, 'shell_contrast':0})
        controls.append(dict(size=size,equal_medium=relative(f,self_split),vacuum_over_reference=np.linalg.norm(vacuum)/np.linalg.norm(f),
                             modal_tail=relative(cylinder_field(**{**params, 'max_order':72}),exact.T)))
        for name, rows in [('grid',grids), ('pairs',pairs),('controls',controls)]:
            with (root/f'astra_modal_{name}.csv').open('w') as out:
                writer = csv.DictWriter(out,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    np.savez_compressed(root/'astra_modal_fields.npz',**samples)
    (root/'astra_modal_cost.json').write_text(json.dumps(dict(cpu=process_time()-cpu,wall=perf_counter()-wall),indent=2))
if __name__ == '__main__':
    run()
