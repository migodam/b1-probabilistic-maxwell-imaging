"""Oracle diagnostic only, after closure. It never writes into the prediction directory."""
from a_score import (verify,store,WORK,setup,TARGETS,read,OUT,write,ARMS,METHOD,med,prefix,FREQ)
from a_metric import Metric,upper,pack,rlc_tangent,gamma_derivative
from a_fit import inputs,field,linear_data,regularizer,fixtures,original_mvp,ledger_sum
from contract import coded,take_upper,load_states,real_rows,write_npz
from scipy import linalg as la
from pathlib import Path
import argparse,numpy as np,time

def wave(s,g,view):
    a=s if view=='ideal' else np.array([coded(z,g[i]) for i,z in enumerate(s)])
    return np.stack([real_rows(take_upper(t)) for t in a])
def norm(a):return float(np.linalg.norm(a))
def rms(a):return norm(a)/np.sqrt(a.size)
def replay(n,t,v,fit,truth,grid):
    x,y,g,sig=inputs(n,t,v)
    key=prefix(n,t,v)
    no_g=wave(truth['fine_s'][:4,:16,:16],g,v)
    pred=wave(fit,g,v)
    old=next(z for z in grid if z['n']==str(n) and z['target']==t and z['view']==v)
    gt=float(old['grid_actual'])
    ratio=rms(pred-no_g)/(sig*gt)
    return dict(clean_training_sigma=rms(pred-no_g)/sig,projected_grid_rms=gt,
                fraction_grid_sse_removed=1-ratio**2)
def account():
    verify()
    rows=read(OUT/'a_endpoints.csv')
    bias=read(OUT/'a_transfer.csv')
    evidence=[]
    for row in rows:
        n,t,v,arm=int(row['n']),row['target'],row['view'],row['arm']
        if arm.startswith('v8'):
            with np.load(store(n)/'predictions'/f'{t}_70_{METHOD[v]}.npz') as p:
                s=p['s_fit'][int(arm=='v8_full')]
        else:
            with np.load(WORK/'a'/f'{prefix(n,t,v)}_{arm}.npz') as p:s=p['fit_s']
        with np.load(store(n)/'vault'/f'{t}.npz') as truth:
            profile=replay(n,t,v,s,truth,bias)
        evidence.append(dict(n=n,target=t,view=v,arm=arm,**profile,
                     **{k:float(row[k]) for k in ('rel_l2','rough_error','train_rms','h1_sigma','h2_sigma')}))
    write('a_absorption.csv',evidence)
    out=[]
    for n in (16,12):
        for v in METHOD:
            for arm in ('v8_fast','v8_full',*ARMS):
                items=[r for r in evidence if (r['n'],r['view'],r['arm'])==(n,v,arm)]
                assert len(items)==6
                out.append(dict(n=n,view=v,arm=arm,**{k:med(items,k) for k in list(items[0])[4:]}))
    write('a_absorption_summary.csv',out)

def gaussian_cost(J,Q,den,seed):
    # Only the visible singular subspace is used. No regularization or actual discrepancy.
    u,s,_=la.svd(J,full_matrices=False,check_finite=False)
    above=s>1.
    s=s[above];u=u[:,above]
    A=u*s
    K0=u.T/s[:,None]
    basis,R=la.qr(Q.whiten(A),mode='economic',check_finite=False)
    K=la.solve_triangular(R,Q.whiten(basis,True).T,check_finite=False)
    eye=np.eye(len(s))
    defect=max(norm(K@A-eye),norm(K0@A-eye))/np.sqrt(len(s))
    assert defect<1e-7
    v0=norm(K0)**2; v=norm(K)**2;bias=norm(K@Q.mu)**2
    np.testing.assert_allclose(v-v0,norm(K-K0)**2,atol=1.e-8,rtol=1.e-7)
    rng=np.random.default_rng(seed)
    e=rng.standard_normal((len(J),512))
    return dict(visible=len(s),left_inverse_error=defect,thermal_variance_ratio=v/v0,
                thermal_mc_ratio=(norm(K@e)/norm(K0@e))**2,thermal_efficiency=v0/v,
                mistaken_mean_bias=np.sqrt(bias)/den,thermal_mse_with_mean=(v+bias)/v0)
def counter(n,t,dev):
    dest=WORK/'counter'/f'n{n}_{t}.npz'
    if dest.exists():return
    tic=time.perf_counter();cpu=time.process_time()
    with np.load(store(n)/'vault'/f'{t}.npz') as p:
        x=p['x_projected'].ravel()
        fine=p['fine_s'][:4,:16,:16];ref_coded=p['coded_clean'];tol=p['tolerance']
    station=fixtures(n,device=dev);led=ledger_sum(station)
    states=field(x,station,'ideal')
    coarse=np.stack([p[0] for p in states])
    R=regularizer(n)
    P=R.T@R
    free=(x>1e-3)&(x<5.5-1e-3)
    edge=P[free]
    den=norm(x)
    out={}
    code,g,_=setup(n)
    for v in METHOD:
        _,data,_,sig=inputs(n,t,v)
        w=wave(fine,g,v)
        clean=wave(fine,[load_states(code,f,tol) for f in FREQ],v)
        if v=='coded':np.testing.assert_allclose(clean,np.stack([real_rows(take_upper(z)) for z in ref_coded]),atol=1e-12)
        y=np.stack([real_rows(take_upper(z)) for z in data])
        c=wave(coarse,g,v)
        residual,blocks=linear_data(states,v,g,data,sig)
        D=np.stack([y-clean,clean-w,w-c],axis=-1).reshape(-1,3)/sig
        np.testing.assert_allclose(D.sum(1),-residual,rtol=1.e-10,atol=1.e-9)
        J=np.concatenate([a[:,free] if H is None else H@a[:,free] for a,H in blocks])
        lhs=J.T@J+edge[:,free].toarray()
        rhs=np.column_stack((-edge@x,J.T@D,-J.T@residual-edge@x))
        answer=la.solve(lhs,rhs,assume_a='pos',check_finite=False)
        b,e,q,d,whole=answer.T
        np.testing.assert_allclose(b+e+q+d,whole,atol=2.e-8,rtol=1.e-7)
        grid_level=rms(D[:,2])
        pred=dict(free=int(free.sum()),bias=norm(b)/den,thermal=norm(e)/den,switch=norm(q)/den,
                  grid=norm(d)/den,no_grid=norm(b+e+q)/den,no_switch=norm(b+e+d)/den,
                  matched=norm(b+e)/den,all_errors=norm(whole)/den,grid_cross=2*(b+e+q)@d/den**2,
                  closure=norm(b+e+q+d-whole)/den,grid_wave_sigma=grid_level,heat_wave_sigma=rms(D[:,0]),
                  switch_wave_sigma=rms(D[:,1]))
        with np.load(WORK/'a'/f'{prefix(n,t,v)}_state.npz') as state:
            Q=Metric(n,v,state['s'],sig)
        pred.update(gaussian_cost(J,Q,den,26041200+n*100+2*TARGETS.index(t)+int(v=='coded')))
        observed=D.sum(1)
        centered=observed-Q.mu
        pred.update(white_total_rms=rms(Q.whiten(centered)),white_no_mean_rms=rms(Q.whiten(observed)),
                    raw_total_rms=rms(observed),scalar_total_rms=rms(observed)/Q.sdev,
                    mean_grid_rel_residual=norm(D[:,2]-Q.mu)/norm(D[:,2]),
                    switch_grid_cosine=float(D[:,1]@D[:,2]/max(norm(D[:,1])*norm(D[:,2]),1e-30)),
                    bae_nll=.5*(rms(Q.whiten(centered))**2+Q.logdet/len(observed)),
                    scalar_nll=.5*((rms(observed)/Q.sdev)**2+2*np.log(Q.sdev)))
        out.update({v+'_'+k:value for k,value in pred.items()})
        out[v+'_pieces']=answer;out[v+'_wave_components']=D
    out.update(n=n,target=t,device=dev,free_ids=np.flatnonzero(free),truth_norm=den,coarse=coarse,
        original_defect=max(p[3] for p in states),seconds=time.perf_counter()-tic,cpu_s=time.process_time()-cpu,
        mvp=original_mvp(station,led))
    write_npz(dest,**out)
    print(n,t,'oracle s',round(out['seconds'],2),flush=True)
def summarize_counter():
    result=[]
    grid=read(OUT/'a_transfer.csv')
    for n in (16,12):
        for t in TARGETS:
            with np.load(WORK/'counter'/f'n{n}_{t}.npz') as p:
                for v in METHOD:
                    row=dict(n=n,target=t,view=v)
                    row.update({k[len(v)+1:]:p[k].item() for k in p if k.startswith(v+'_') and p[k].ndim==0})
                    row.update({k:p[k].item() for k in ('seconds','cpu_s','original_defect','mvp')})
                    old=next(z for z in grid if z['n']==str(n) and z['target']==t and z['view']==v)
                    row['vs_parent_grid_rel']=abs(row['grid_wave_sigma']/float(old['grid_actual'])-1)
                    assert row['vs_parent_grid_rel']<.002
                    result.append(row)
    write('a_local_oracle.csv',result)
    summary=[]
    for n in (16,12):
        for v in METHOD:
            g=[r for r in result if (r['n'],r['view'])==(n,v)]
            summary.append(dict(n=n,view=v,**{k:med(g,k) for k in list(g[0])[3:]},
              grid_worsens=sum(z['all_errors']>z['no_grid'] for z in g)))
    write('a_local_oracle_summary.csv',summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='mps',choices=['mps','cpu'])
    p.add_argument('--score',action='store_true')
    args=p.parse_args()
    account()
    if not args.score:
        for n in (16,12):
            for t in TARGETS:counter(n,t,args.device)
    summarize_counter()
