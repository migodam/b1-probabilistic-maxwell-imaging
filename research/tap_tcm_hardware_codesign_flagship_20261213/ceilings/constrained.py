"""Dual-certified 2-return amplitude ceilings. Three LP rows regardless of the state count."""
from common import *
from scipy.optimize import linprog
from oracle import routes,load_tone,TMP,TRIALS,PILOT
from catalog import LAMS,F
import warnings, csv
from scipy.optimize import OptimizeWarning
def calibration(name,fr):
    layout=json.loads((d.DATA/'frozen_layout.json').read_text())
    src='S1' if name=='S1' else layout['chosen']
    a0=np.load(d.DATA/'calibration'/f'{src}_main_{int(round(fr*1000))}.npz')
    target=np.array(layout['targets'][str(float(fr))]['point'])
    values=np.vstack([hw.powers(a0['z'],a0['zb'],fr,ALL,r,hw.gain(name)) for r in range(routes(name,fr))])
    codes,r,w=hw.plan(name,fr)
    idx=codes.astype(int)@(3**np.arange(7,-1,-1))+N*r.astype(int)
    P=values/target-1.
    assert np.max(abs(P[idx].T@w/K))<1e-8
    return P,idx,w
def optimize(P,b,idx,certify=1e-9):
    # Add only constraints that violate the best supporting plane. Explicitly shift the
    # intercept by the full-set maximum violation so an unfinished iteration remains a bound.
    peak=b.max()
    bn=b/peak
    ids=np.unique(np.r_[idx,np.argsort(-bn)[:8]])
    for k in range(256):
        x=np.column_stack((np.ones(len(ids)),P[ids]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            sol=linprog(-bn[ids],A_eq=x.T,b_eq=[1.,0.,0.],bounds=(0,None),method='highs-ds',
                       options={'threads':1,'dual_feasibility_tolerance':1.e-10,'primal_feasibility_tolerance':1.e-10})
        if not sol.success:raise ArithmeticError(sol.message)
        dual=-sol.eqlin.marginals
        err=bn-(dual[0]+P@dual[1:])
        extra=max(0.,err.max())
        if extra<certify:break
        viol=np.argpartition(-err,7)[:8]
        nxt=np.unique(np.r_[ids,viol[err[viol]>certify]])
        if len(nxt)==len(ids):break
        ids=nxt
    dual[0]+=extra+2.e-13
    dual*=peak
    support=ids[sol.x>1.e-12]
    weights=sol.x[sol.x>1.e-12]
    low=b[support]@weights
    relgap=(dual[0]-low)/max(low,1e-30)
    mismatch=max(np.max(abs(weights@P[support])),abs(weights.sum()-1))
    if mismatch>1e-7 or len(support)>3 or not (-1e-8<relgap<1e-4):
        raise ArithmeticError((relgap,mismatch,len(support),dual,extra,low))
    return dict(indices=support,weights=weights,lower=low,upper=dual[0],dual=dual,gap=relgap,
                mismatch=mismatch,rounds=k+1,n_states=len(b),min_dwell=min(weights)*K,
                dual_vio=(b-dual[0]-P@dual[1:]).max()/max(low,1e-30))
def solven(B,cal):
    P,idx,w=cal
    results=[optimize(P,b,idx) for b in B]
    mean=optimize(P,B.mean(axis=0),idx)
    pilot=B[:,mean['indices']]@mean['weights']
    selected=np.stack([B[:,s['indices']]@s['weights'] for s in results],axis=1)
    return results,mean,pilot,selected
def pool(name,cal,fr):
    store=load_tone(name,fr)
    B=store['all_b']
    P,idx,wt=cal
    results,mean,pilot,selected=solven(B[-8:],cal)
    prows=[optimize(P,b,idx) for b in B[:-8]]
    rows=prows+results
    info=K*np.array([s['lower'] for s in rows])
    upper=K*np.array([s['upper'] for s in rows])
    i=mean['indices']
    c=ALL[i%N];r=i//N
    zero=scan(store['Z0'],c,fr,r,name)[0]
    waves=np.stack([scan(z,c,fr,r,name)[0]-zero for z in store['Z'][-8:]])
    waves=waves*np.sqrt(mean['weights']*PILOT)[None,:,None]
    return dict(fr=fr,arm=name,solutions=rows,static=mean,
       targets=list(store['ids'].astype(str)),nominal=B[:,idx]@wt,lower=info,upper=upper,
       pilot_fisher=pilot*PILOT,selected_fisher=selected*(K-PILOT)),waves
def probe(entries,waves):
    # Single fixed feasible prefix and conditional feasible suffix. Each block matches both moments.
    rng=np.random.default_rng(261213071)
    Y=np.concatenate([w.reshape(8,-1) for w in waves],axis=-1)
    reps=256
    Z=rng.standard_normal((8,reps,Y.shape[1]))+1j*rng.standard_normal((8,reps,Y.shape[1]))
    corr=Y/la.norm(Y,axis=1)[:,None]
    pilot=sum(e['pilot_fisher'] for e in entries)
    selected=sum(e['selected_fisher'] for e in entries)
    static=K*sum(e['static']['lower'] for e in entries)
    static_ub=K*sum(e['static']['upper'] for e in entries)
    free=sum(e['upper'][-8:].mean() for e in entries)
    truth=np.arange(8)[:,None]
    rows=[]
    conf={}
    for mult in [.25,1,4,16,64]:
        scores=((Y[:,None]+Z*(SIG*mult))@corr.conj().T).real
        pred=scores.argmax(axis=-1)
        tie=(scores.max(axis=-1)<=0)
        pred[tie]=rng.integers(0,8,size=int(tie.sum()))
        achieved=pilot[:,None]+selected[truth,pred]
        conf[str(mult)]=np.stack([np.bincount(r,minlength=8) for r in pred])
        rows.append(dict(design=entries[0]['arm'],sigma=mult,hit=(truth==pred).mean(),
                         oracle_upper=free/static,static_lo=static/static_ub,
                         G_actual=achieved.mean()/static_ub,G_perfect=np.mean(pilot+selected.diagonal())/static_ub,
                         static=static/mult**2,actual=achieved.mean()/mult**2,
                         eqSNR=np.sqrt(achieved.mean()/static_ub),miss=int((truth!=pred).sum())))
    np.savez_compressed(OUT/f"matched_probe_{entries[0]['arm']}.npz",Y=Y,selected=selected,pilot=pilot,**conf)
    return rows
def modes(name,cal):
    B=np.load(TMP/f'catalog_{name}.npz')['b']
    C=np.load(OUT/f'catalog_{name}.npz')
    scores=[]
    archive={}
    for typ in ['unit','balanced']:
        W=np.load(OUT/f'catalog_scores_{name}_{typ}.npz')['weights']
        for i,lam in enumerate(LAMS):
            res,mean,pil,selected=solven(B[i]*W[i,:,None]**2,cal)
            ids=mean['indices']
            cq=ALL[ids%N]
            wave=np.stack([scan(z,cq,F,ids//N,name)[0] for z in C['Z']])
            power=np.sqrt(mean['weights']*PILOT)
            Y=(wave*power[None,:,None]).reshape(16,-1)
            dist=la.norm(Y[:,None]-Y[None,:],axis=-1)/SIG
            np.fill_diagonal(dist,np.inf)
            ub=np.minimum(1,ndtr(-dist/2).sum(axis=1))
            head=PILOT*pil
            fn=(K-PILOT)*selected
            exact=np.mean(head+np.diag(fn))
            lower=np.mean(head+np.diag(fn)*(1-ub))
            r=K*mean['upper']
            free=K*np.mean([a['upper'] for a in res])
            scores.append(dict(arm=name,weights=typ,lam=lam,static_info=K*mean['lower'],dmin=dist.min(),
                mean_p_err_bound=ub.mean(),G_lower=lower/r,G_upper=exact/(K*mean['lower']),
                oracle_upper=free/(K*mean['lower']),active_lb=lower,snr_lb=np.sqrt(lower/r),
                prefix_min=min(mean['weights'])*PILOT,suffix_min=min(s['min_dwell'] for s in res)*(K-PILOT)/K))
            archive[f'{typ}_{lam}']=dict(static=mean,solutions=res,head=head,tail=fn,misclassification=ub)
    d.dump(OUT/f'matched_modes_{name}.json',archive)
    return scores
def main():
    start=d.clock()
    allrows=[];aux=[];pr=[];audit=[]
    for name in ['S1','S2','S3']:
        entries=[];waves=[]
        for fr in FS:
            cal=calibration(name,fr)
            m,w=pool(name,cal,fr)
            entries.append(m);waves.append(w)
            if fr==F:aux.extend(modes(name,cal))
        d.dump(OUT/f'matched_{name}.json',entries)
        target=entries[0]['targets']
        gains=sum(e['nominal'] for e in entries)
        lo=sum(e['lower'] for e in entries)
        hi=sum(e['upper'] for e in entries)
        for t,l,u,y in zip(target,lo,hi,gains):
            allrows.append(dict(design=name,target=t,plan=y,lo=l,hi=u,ceil_over_plan=np.sqrt(u/y),gap=(u-l)/l))
        pts=probe(entries,waves)
        print('probe',pts[1],flush=True)
        pr.extend(pts)
        print('hist',name,np.round((hi/gains)**.5,4)[:7],flush=True)
    for name in ['S1','S2','S3']:
        sols=[]
        tab=json.loads((OUT/f'matched_{name}.json').read_text())
        for en in tab:sols.extend([*en['solutions'],en['static']])
        for en in json.loads((OUT/f'matched_modes_{name}.json').read_text()).values():
            sols.extend([*en['solutions'],en['static']])
        stat=dict(design=name,LPs=len(sols),max_gap=max(sol['gap'] for sol in sols),
                  max_mismatch=max(sol['mismatch'] for sol in sols),max_dual_vio=max(sol['dual_vio'] for sol in sols),
                  max_support=max(len(sol['weights']) for sol in sols),min_dwell=min(sol['min_dwell'] for sol in sols),
                  max_rounds=max(sol['rounds'] for sol in sols))
        audit.append(stat)
        print('cert',stat,flush=True)
    outcsv('matched_certificates',audit)
    outcsv('matched',allrows)
    outcsv('matched_probe',pr)
    outcsv('matched_modes',aux)
    write_cost(start,'matched')
if __name__=='__main__':main()
