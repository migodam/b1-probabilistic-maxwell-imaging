"""No labels. Check the projected QP bound, row weights, restart, SIMD and SciPy."""
import argparse
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np

import converge as cv
from reconstruct import MaterialObjective
from study import SOURCE, W, load, write_json, write_npz


def qp_check():
    rng = np.random.default_rng(71212289)
    err = []
    for _ in range(12):
        n = 5
        a = rng.normal(size=(n+1,n))
        h = a.T@a + cv.M*np.eye(n)
        g = 10*rng.standard_normal(n)
        x = rng.choice([0.,.3,2.,5.5],size=n)
        z = dict(x=x,H=h,g=g,cost=1.,defect=np.zeros(4))
        cert = cv._certificate(z)
        # Independent exhaustive check over all faces of the box.
        truth = 0.
        for mask in itertools.product((-1,0,1),repeat=n):
            mask = np.asarray(mask)
            free = np.flatnonzero(mask==0)
            p = np.where(mask<0,-x,np.where(mask>0,5.5-x,0.))
            p[free] = np.linalg.solve(h[np.ix_(free,free)],(-g-h@p)[free])
            if np.all((x+p>=-1.e-12)&(x+p<=5.5+1.e-12)):
                truth = max(truth,-g@p-.5*p@(h@p))
        err.append(cert['model_drop_bound']-truth)
    assert min(err)>-1.e-10 and max(err)<1.e-8, err
    return dict(examples=len(err),max_error=float(np.max(np.abs(err))))


def row_check(y, sigma, c):
    rng = np.random.default_rng(71212317)
    x = .1 + .05*rng.random(cv.P)
    direction = rng.normal(size=cv.P)
    m = cv._fixture(False,False)
    out = []
    for k in (8,12,16,24):
        sig = sigma*rng.uniform(.65,1.35,size=(4,k))
        pkt = cv._input(c[:k],y[:,:k],sig,c)
        p = cv._Problem(pkt,m)
        p.bands(4)
        state = p.accept(p.evaluate(x))
        parent = MaterialObjective(m,'pm_one_stage',p.gamma,p.y,1.,None)
        r,j = parent.evaluate(x)
        w = np.ones(len(r))
        w[:80*k] = np.repeat(np.repeat(1/sig[:,None,:],2,axis=1),10,axis=2).ravel()
        rc = .5*np.sum((r*w)**2)
        gc = j.rmatvec(r*w*w)
        hc = j.rmatvec(j.matvec(direction)*w*w)
        err = [abs(state['cost']/rc-1), cv._relative(state['g'],gc),
               cv._relative(state['H']@direction,hc)]
        assert max(err) < 1.e-11,err
        out.append(dict(k=k,cost_rel=err[0],gradient_rel=err[1],normal_rel=err[2]))
    return out


def smoke(y, sigma, c, folder, k):
    keys = ['kkt','kkt_raw','model_drop_bound','model_step','objective','max_resid',
            'segments','nfev','fit_s','predict_s','setup_s','mvp','cpu_s','stop',
            'four_trials','converged','step','rel_drop']
    a = (c[:k],y[:,:k],sigma*np.linspace(.95,1.05,k) if k!=24 else sigma,c)
    z = None
    if k == 8:
        z = cv.fit(*a,max_trials=1)
        assert not z['converged'] and z['stop']=='segment_limit'
        tmp = folder/'resume.npz'
        write_npz(tmp,**z)
        z = load(tmp)
        try:
            cv.fit(*a[:2],a[2]*1.001,c,resume=z,max_trials=1)
        except ValueError:
            pass
        else:
            raise RuntimeError("A changed sigma was accepted by resume")
    z = cv.fit(*a,resume=z)
    assert z['nfev']==len(z['trace_bands'])==z['stage_nfev'].sum()
    assert np.all(z['trace_rel_drop'][z['trace_accepted']&~z['trace_entry']]>0.)
    assert z['mvp']==z['fit_mvp']+z['predict_mvp']
    assert all(np.asarray(v).dtype!=object for v in z.values())
    assert z['h1'].shape==(4,24,2,4) and z['h2'].shape==(24,4,4)
    assert z['train_pred'].shape==(4,k,4,4)
    report = {key:np.asarray(z[key]).item() for key in keys}
    report.update(k=k,audit=cv.audit(*a,z))
    assert report['audit']['audit_ok']
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k',nargs='*',type=int,default=[8,12,16,24])
    parser.add_argument('--out',type=Path,default=W/'solverdev')
    args=parser.parse_args()
    tic=perf_counter()
    args.out.mkdir(exist_ok=True,parents=True)
    c=load(SOURCE/'legal/design.npz')['codes']
    f=load(SOURCE/'legal/four_cubes.npz')
    y,sigma=f['coded_70'],float(f['coded_sigma_70'])
    result=dict(qp=qp_check(),weighting=row_check(y,sigma,c),fits=[])
    print(result,flush=True)
    for k in args.k:
        record=smoke(y,sigma,c,args.out,k)
        print(record,flush=True)
        result['fits'].append(record)
    result['wall_s']=perf_counter()-tic
    write_json(args.out/'tests.json',result)


if __name__=='__main__':
    main()
