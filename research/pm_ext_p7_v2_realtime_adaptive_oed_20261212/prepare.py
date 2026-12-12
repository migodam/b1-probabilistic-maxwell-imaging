"""One-time empty Green operators and three static references."""
from study import *
from time import perf_counter,process_time
from oed import empty_state,nominal,precision,gram,greedy
import argparse

def network(dc,sg,k):
    """Exact sequential D for four independent complex reciprocal networks.
    0.06 std per Cartesian entry. Use the determinant lemma in 10 complex rows.
    Re-factor from scratch on every pick to avoid inverse-update drift.
    """
    from scipy.linalg import solve_triangular
    seen=[]; gains=[]
    eps=(sg/.06)**2
    i136=np.eye(dc.shape[-1])*eps
    for _ in range(k):
        score=0.
        for d in dc:
            obs=d[seen].reshape(-1,len(i136))
            l=np.linalg.cholesky(obs.conj().T@obs+i136)
            z=solve_triangular(l,d.reshape(-1,len(i136)).conj().T,lower=True,check_finite=False)
            z=z.T.reshape(d.shape)
            chol=np.linalg.cholesky(np.eye(10)+z@z.conj().swapaxes(-1,-2))
            score=score+4*np.log(np.diagonal(chol,axis1=1,axis2=2).real).sum(1)
        score[seen]=-np.inf
        seen.append(int(np.argmax(score)))
        gains.append(float(score[seen[-1]]))
    return seen,gains

def build():
    log={}
    t,pc=perf_counter(),process_time()
    state=empty_state()
    gg=gram(state)
    q=np.indices((12,12,12)).reshape(3,-1)//2
    u=np.eye(216)[np.ravel_multi_index(q,(6,6,6))]
    reg=(u*(precision()@u)).sum(0)
    t0=perf_counter()
    data=[coded(s,g,derivative=True) for (s,*_),g in zip(state,nominal())]
    ix,iy=ACTIVE_UPPER
    blank=np.stack([a[:,ix,iy] for a,_ in data],axis=1)
    dc=np.stack([j.reshape(len(POOL),10,-1) for _,j in data])
    atom=np.stack([j@(r[1]@u) for r,j in zip(state,dc)],axis=1)
    energy=(np.abs(atom)**2).sum(2)
    cache=dict(pool=POOL,blank=blank,atom=atom.astype('complex64'),energy=energy,
               g=energy.sum(1),reg=reg,archive=load(SOURCE/'legal/design.npz')['codes'])
    log.update(empty_wall_s=t0-t,born_wall_s=perf_counter()-t0,max_residual=float(max(r[-1] for r in state)),
               atom_max_abs_roundoff=float(np.abs(cache['atom']-atom).max()),books=[])
    print('prepared',log,'energy',np.percentile(cache['g'],[0,50,100]),flush=True)
    for snr in SNRS:
        for k in KS:
            d,sg=base(snr,k)
            start=perf_counter()
            ids=greedy(gg,sg,[],k)[0]
            check=V1/f'legal/four_cubes_{snr}_empty_k{k}_t{2*k}.npz'
            if check.exists(): assert np.array_equal(load(check)['codes'],POOL[ids])
            cache[f'empty_{snr}_{k}']=ids
            log['books'].append(dict(snr=snr,k=k,arm='empty',seconds=perf_counter()-start,ids=ids))
    np.savez(W/'cache.npz',**cache)
    print('empty books ready',perf_counter()-t,flush=True)
    fi={}
    for snr in SNRS:
        for k in KS:
            start=perf_counter()
            ids,gains=network(dc,base(snr,k)[1],k)
            fi[f'network_{snr}_{k}']=ids
            log['books'].append(dict(snr=snr,k=k,arm='network',seconds=perf_counter()-start,ids=ids,gains=gains))
            print('network',snr,k,perf_counter()-start,flush=True)
    write_npz(W/'network.npz',**fi)
    log.update(wall_s=perf_counter()-t,cpu_s=process_time()-pc,cache_bytes=(W/'cache.npz').stat().st_size)
    write_json(W/'static.json',log)
if __name__=='__main__':build()
