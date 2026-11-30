"""Exact nonlinear window-action test on one public 4-lambda pilot, without image labels."""
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from scipy.linalg import solve
from inputs import load_public, public_path
from physical import BackgroundSolver, GreenFFT

HERE = Path(__file__).resolve().parent


def replay():
    t0, c0 = perf_counter(), process_time()
    public, _ = load_public(public_path('B_P01', .05))
    full_b, s, y, xy = [public[k] for k in ('B','S','Y','centers')]
    g = GreenFFT(64, 1., public['k0'], float(public['radius']))
    score = np.maximum((full_b.conj() * (s.conj().T @ y)).real.sum(1), 0.)
    m = .8 * score / score.max()
    mask = (abs(xy) < .25).all(axis=1)
    idx = np.flatnonzero(mask)
    target_delta = .55 * np.cos(2*np.pi*xy[idx,0]/.5) * np.cos(2*np.pi*xy[idx,1]/.5)
    delta = np.maximum(target_delta, -m[idx])
    m_new = m.copy()
    m_new[idx] += delta
    incs = [0, 10, 20, 30]
    b = full_b[:,incs]
    background = BackgroundSolver(g, m, rtol=1e-10)
    before = background.forward(b,s)
    after = BackgroundSolver(g,m_new,rtol=1e-10).forward(b,s)
    observed_change = after.prediction-before.prediction
    u = delta[:,None] * after.total_field[idx]
    lifted = np.zeros_like(b)
    lifted[idx] = u
    exact = background.solve(lifted)
    assert exact.qualified
    def relative(a,b):
        return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    exact_h = g.apply(exact.solution)[idx]
    bare = g.local_matrix(idx)
    rows = []
    for alpha in (0., .6):
        local = g.with_attenuation(alpha).local_matrix(idx) if alpha else bare
        approx_u = solve(np.eye(len(idx))-delta[:,None]*local, delta[:,None]*before.total_field[idx])
        lifted[idx] = approx_u
        approx = background.solve(lifted)
        assert approx.qualified
        rows.append(dict(alpha=alpha, effective_propagation_output_relative_error=relative(local@u,exact_h),
                         local_source_relative_error=relative(approx_u,u),
                         port_change_relative_error_using_exact_background_radiation=relative(s@approx.solution,observed_change),
                         port_change_error_relative_to_observations=float(np.linalg.norm(s@approx.solution-observed_change)/np.linalg.norm(y[:,incs])),
                         residue=approx.receipt()))
    result = dict(pilot='B_P01__n05', grid=64, roi_lambda=4, window='2 lambda square at centre', cells=len(idx), incidences=incs,
                  baseline='0.8 times positive part of full-training adjoint at air, normalized by its maximum; calibration probe', proposal='0.55*cos(2pi*x/.5)*cos(2pi*y/.5) clipped at total material >=0; prescribed signed update',
                  max_contrast_base=float(m.max()), min_delta=float(delta.min()), max_delta=float(delta.max()),
                  exact_reconstruction_current_relative_error=relative(exact.solution,after.current-before.current),
                  exact_reconstruction_port_change_relative_error=relative(s@exact.solution,observed_change),
                  exact_local_constitutive_relative_error=relative(delta[:,None]*(before.total_field[idx]+exact_h),u),
                  bare_radiation_error_same_exact_source=relative(s[:,idx]@u,observed_change),
                  full_change_over_measured_norm=float(np.linalg.norm(observed_change)/np.linalg.norm(y[:,incs])),
                  rows=rows, base=before.solve.receipt(), changed=after.solve.receipt(), updated=exact.receipt(),
                  counts=dict(g.counts), total_cpu_s=process_time()-c0,total_wall_s=perf_counter()-t0)
    (HERE/'ASTRA_WINDOW_REPLAY.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if isinstance(v,float)})
    print([{k:v for k,v in row.items() if k!='residue'} for row in rows])


if __name__=='__main__':
    replay()
