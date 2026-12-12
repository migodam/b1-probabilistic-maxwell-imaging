"""Fit the historical five-anchor map and B-only roots. Save legal wave derivatives."""
from freq_paths import OUT, OBS
import json
from time import perf_counter, process_time
from branch_history import F, np
from branch_model import Local, series_board, band_gls, anchor_covariance
from calibration import fit_chart, _pack
from bench import get_ideal, STATES
from simulate import SIGMA, loads_at

def now():
    return np.array([perf_counter(),process_time()])

def fit(i,j,raw):
    start = now()
    n = raw.shape[-1]
    board = series_board(n,.5)
    known = loads_at(board, np.broadcast_to(np.eye(n),(len(F),n,n)))
    ideal = get_ideal(known)
    fixture = np.stack([board[x] for x in ['off', 'series', 'series_witness']],axis=1)
    ls, rr, fail = [], [], []
    for k,f in enumerate(F):
        chart, status = fit_chart(known[k], raw[:len(STATES),k], ideal[k])
        # B-only: neither the C wave nor a C-derived warm start is available here.
        one = Local(chart, fixture[k], np.stack([raw[-2,k], np.zeros((n,n),complex)]))
        _, _, roots = one.roots(mixed=f>=3.3e9)
        ls.append(one)
        rr.append(roots)
        fail.append(not(status['success'] and status['locally_identifiable']))
    d = ls[0].size
    nf, nr = len(F), max(map(len,rr))
    q0 = np.zeros((nf,nr,n,n),dtype=complex)
    witness_mean = np.zeros((nf,nr,d))
    witness_whiten = np.zeros((nf,nr,d,d))
    W = np.zeros((nf,nr,2*d,2*d))
    valid = np.zeros((nf,nr),bool)
    for k,(one,roots) in enumerate(zip(ls,rr)):
        anc = anchor_covariance(one.chart, known[k], SIGMA)
        for h,root in enumerate(roots):
            r,J = one.rj(root.u)
            M = np.hstack([-J[d:]@np.linalg.pinv(J[:d],rcond=1e-11), np.eye(d)])
            C = one.raw_covariance(root.u, known[k], SIGMA, chart_cov=anc)
            witness_mean[k,h] = M@r
            witness_whiten[k,h] = np.linalg.inv(np.linalg.cholesky(M@C@M.T))
            q0[k,h] = root.u
            W[k,h] = np.linalg.inv(np.linalg.cholesky(C))
            valid[k,h] = True
    vals = dict(a=np.stack([l.chart.a for l in ls]), k=np.stack([l.chart.k for l in ls]),
                q=np.stack([l.chart.q for l in ls]), board=fixture, known=known, fail=fail,
                roots=q0, valid=valid, mean=witness_mean, factor=witness_whiten, W=W,
                frontend_time=now()-start)
    if j==0:
        refstart = now()
        selected, whiteners, picks = [], [], []
        for k,(one,roots) in enumerate(zip(ls,rr)):
            one.waves[1] = raw[-1,k]
            pick = one.witness(roots, known[k], SIGMA)[0]
            u, w, _, _ = one.refined(roots, known[k], SIGMA, covariance_reference=roots[pick].u)
            picks.append(pick)
            selected.append(u)
            whiteners.append(w)
        local_time = now() - refstart
        refstart = now()
        smooth, steps, status = band_gls(ls, selected, whiteners)
        vals.update(ref_local=selected, ref_band=smooth, ref_steps=steps, ref_status=status,
                    ref_pick=picks, ref_local_time=local_time, ref_band_time=now()-refstart)
    return vals

def run():
    if (OUT/'closed.json').exists():
        raise RuntimeError('Already closed')
    dest = OUT/'front'
    dest.mkdir(parents=True,exist_ok=True)
    for j in [0,4,5,6]:
        for i in range(len(OBS)):
            path = dest/f'{i}_{j}.npz'
            if path.exists():
                continue
            with np.load(OUT/'in'/f'{i}.npz',allow_pickle=False) as z:
                v = z['waves'][j]
            vals = fit(i,j,v)
            with path.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f, **vals)
            path.with_suffix('.part').replace(path)
            print(f'{i} {j} front wall/cpu',vals['frontend_time'],'failed',sum(vals['fail']), flush=True)
if __name__=='__main__':
    run()
