"""Audit the saved objectives and explain the state-system work.

One initial constitutive derivative per geometry. No refits or oracle tuning.
The full 12-port system is differentiated directly. The regularizers are
reconstructed with a prior-whitened SVD instead of a posterior linear solve.
"""
from common import HERE,CACHE,COND,GEOS,study_for,np,threadpool_limits,read_json
from argparse import ArgumentParser
from collections import defaultdict
import csv


def initial(g):
    study = study_for(g)
    data = study.arrays
    conf = study.contract['conditions'][COND]
    sigma = np.hypot(conf['thermal_sigma'],conf['model_sigma'])
    A = data['p4_active']
    gamma = data[COND+'_gamma']
    y = data[COND+'_raw']
    z,dz = study.model.forward(np.full(216,.12),jac=True)
    eye = np.eye(len(z))
    P = np.linalg.solve(eye+z,eye)
    S = P@(z-eye)
    def stacked(loads):
        # b = S(a_ext + Db), so db = (I-SD)^-1 (I+Z)^-1 dZ (I-S)(a_ext + Db).
        diag = np.zeros((len(loads),len(z)),complex)
        diag[:,np.setdiff1d(np.arange(len(z)),A)] = loads
        J = eye-S*diag[:,None,:]
        U = np.linalg.inv(J)
        b = U@S[:,A]
        rhs = (eye-S)@(eye[:,A]+diag[:,:,None]*b)
        G = np.einsum('kai,ijv,kjb->kabv',(U@P)[:,A],dz,rhs,optimize=True)
        i,j = np.triu_indices(len(A))
        B = G[:,i,j].reshape(-1,216)/sigma
        return b[:,A],np.vstack((B.real,B.imag))
    raw,K = stacked(gamma)
    sse = np.sum(np.abs(np.triu((raw[None]-y)/sigma))**2,axis=(1,2,3))
    _,Km = stacked(gamma*0)
    return K,Km,sse


def metrics(K):
    I = np.eye(216)
    blocks = [I/.75]
    idx = I.reshape(6,6,6,-1)
    for i in range(3):
        blocks.append(np.diff(np.moveaxis(idx,i,0),axis=0).reshape(-1,216)/.55)
    L = np.vstack(blocks)
    Q = L.T@L
    M = np.linalg.cholesky(Q)
    U = np.linalg.solve(M.T,I)
    _,s,Vt = np.linalg.svd(K@U,full_matrices=False)
    low = 1./(1.+s**2)
    weak = M@((Vt.T*low)@Vt)@M.T
    strong = Q-weak
    diagV = ((U@Vt.T)**2)@low
    rho = 1-low.mean()
    c = np.max(np.abs(L),axis=1)
    A = L/c[:,None]
    # Gain for each row via the norm reduction in a whitened SVD.
    atoms = (A@U@Vt.T)**2
    gain = (atoms@(1.-low))/(atoms.sum(axis=1)*(atoms@low))
    euclidean = A/(A*A).sum(axis=1)[:,None]
    direct = ((K@euclidean.T)**2).sum(axis=0)
    return Q,weak,strong,rho,diagV,A,c,gain,direct


def gains(prior,mode):
    if mode=='root-unit': return np.ones_like(prior[-2])
    if mode=='root-diag': return prior[-1]
    gain = prior[-2].copy()
    if mode in ('avg','root-avg','root-med','root-perm'):
        rng = np.random.default_rng(20261212)
        for values in (gain[:216],gain[216:]):
            if mode=='root-perm': values[:] = values[rng.permutation(len(values))]
            elif mode=='root-med': values[:] = np.median(values)
            else: values[:] = np.mean(values)
    return gain


def penalty(x,mode,prior):
    Q,weak,strong,rho,v,A,c,_,_ = prior
    p = x/(1+x/3.)
    def quad(a,H):
        return ((a@H)*a).sum(axis=1)
    if mode in ('dbim','exact'): return quad(x,Q)
    if mode=='polar': return quad(p,Q)
    if mode=='profile': return quad(x,Q)+np.log1p(x*x/v).sum(axis=1)
    if mode in ('split','matched'): return quad(x,weak)+quad(p,strong)
    if mode=='flip': return quad(x,strong)+quad(p,weak)
    if mode=='isotropic': return (1-rho)*quad(x,Q)+rho*quad(p,Q)
    if mode in ('edge','avg','air','trf-root') or mode.startswith('root'):
        g = gains(prior,mode)
        d2 = (x@A.T)**2
        if mode=='trf-root' or mode.startswith('root'): penalty = 2*d2/(np.sqrt(1+g*d2)+1)
        else: penalty = np.divide(np.log1p(g*d2),g,out=d2.copy(),where=g>0)
        return penalty@(c*c)
    raise ValueError(mode)


def residual(a,b):
    return float(np.max(np.abs(a-b)/np.maximum(1.,np.abs(b))))


def check(g,store,priors,sse):
    seal = read_json(store/'seal.json')
    for rec in seal['rows']:
        if rec['geometry']!=g: continue
        mode = rec['method']
        i = int(rec['object'][-2:])-1
        prior = priors[mode in ('matched','air','root-air')]
        with np.load(store/'fits'/rec['path'],allow_pickle=False) as z:
            xs = z['x_trace'].reshape(-1,216)
            ids = z['trace_indices'] if 'trace_indices' in z else np.arange(len(xs))
            k0 = int(np.count_nonzero(z['x']))
            counts = np.count_nonzero(xs,axis=1)
            assert np.all((xs>=0)&(xs<=4))
            err = 0.
            if 'resolved_fraction' in z: err = residual(z['resolved_fraction'],prior[3])
            if 'profile_variance' in z: err = residual(z['profile_variance'],prior[4])
            if 'gains' in z: err = residual(z['gains'],gains(prior,mode))
        costs = np.asarray(rec['objective'])[ids]
        sse_data = np.asarray(rec['data_history'])[ids]
        pen = penalty(xs,mode,prior)
        delta = residual(costs-sse_data,pen)
        data_delta = residual(sse_data[0],sse[i])
        assert max(err,delta,data_delta)<1.e-7,(rec['path'],err,delta,data_delta)
        yield dict(loop=seal['loop'],geometry=g,object=rec['object'],method=mode,
                   nnz_endpoint=k0,nnz_median_saved=float(np.median(counts)),
                   nnz_min_saved=int(min(counts)),nnz_max_saved=int(max(counts)),
                   nfev=rec['nfev'],stored=len(xs),wall_s=rec['wall_s'],cpu_s=rec['cpu_s'],
                   wall_per_eval_s=rec['wall_s']/rec['nfev'],cpu_per_eval_s=rec['cpu_s']/rec['nfev'],
                   resolvable_share=float(prior[3]) if mode in ('split','flip','isotropic','matched') else None,
                   max_penalty_delta=delta,initial_wave_sse_delta=data_delta,parameter_delta=err)


def main(loops):
    output = defaultdict(list)
    for g in GEOS:
        K,Km,sse = initial(g)
        priors = [metrics(M) for M in (K,Km)]
        for loop in loops:
            records = list(check(g,CACHE/loop,priors,sse))
            output[loop].extend(records)
            print(loop,g,len(records),max(r['max_penalty_delta'] for r in records),flush=True)
    for loop,rows in output.items():
        dest = HERE/'evidence'/loop/'state_work.csv'
        with dest.open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--loop',nargs='+',choices=('L1','L2','L3','L4','L5'),required=True)
    with threadpool_limits(limits=1):
        main(p.parse_args().loop)
