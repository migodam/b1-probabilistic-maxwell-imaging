"""Enumerate every ternary state and every allowed feed route, frequency by frequency."""
from common import *
from scipy.linalg import cholesky
TMP=Path(os.environ.get('PILLAR_BOUNDS_SCR',d.SCR/'ceilings'))
TMP.mkdir(exist_ok=True,parents=True)
PILOT=4
M=8
TRIALS=256
def cases():
    p=np.load(TOP/'kernel/data/parents.npz')
    old=np.stack([d.resample(x,8).ravel() for x in p['fine']])
    ids=['ball',*p['objects'],*['sector%02d'%(j+1) for j in range(M)]]
    return np.vstack((d.ball(8)[None],old,sectors())),list(map(str,ids))
def routes(name,fr):
    return 16 if (name=='S3' and fr!=3.) else 1
def draw_pool(name,fr):
    rng=np.random.default_rng(261213077+round(fr*1000))
    n=routes(name,fr)
    return np.concatenate([r*N+rng.choice(N,544//n,replace=False) for r in range(n)])
def design_D(name,fr,m):
    pool=draw_pool(name,fr)
    z,E,G,q=m
    wave,i=scan(z,ALL[pool%N],fr,pool//N,name)
    blocks=np.eye(64).reshape(4,4,4,64).repeat(2,0).repeat(2,1).repeat(2,2).reshape(512,64)
    source=(2*d.jac(E,np.eye(12)[None],q))@blocks
    C=(op(i)@source)*(.1/SIG)
    L=np.concatenate((C.real,C.imag),axis=1)
    U=np.eye(64)
    take=[]
    hist=[]
    for it in range(K):
        Sc=np.eye(20)+(L@U)@L.transpose(0,2,1)
        inc=np.linalg.slogdet(Sc)[1]
        inc[take]=-np.inf
        p=int(np.argmax(inc))
        hist.append(inc[p])
        take.append(p)
        V=L[p]@U
        U-=V.T@la.solve(Sc[p],V,assume_a='pos')
        U=(U+U.T)/2
    assert len(np.unique(pool[take]))==K
    return pool[take],np.array(hist)
def zproj(m,x):
    z,E,G,q=m
    ii=np.nonzero(np.repeat(x,3))[0]
    dX=np.repeat(x,3)[ii]
    M=G[np.ix_(ii,ii)]*(-dX)
    M.flat[::len(ii)+1]+=1
    Ec=la.solve(M,E[ii],overwrite_a=True,check_finite=False)
    return z-q*E[ii].T@(dX[:,None]*Ec),-q*Ec.T@(dX[:,None]*Ec)
def get_B(name,fr,z,dz):
    # b[j,c] uses exact S for finding x_j and exact derivative for dilating x_j.
    n=routes(name,fr)
    r=np.empty((n,N))
    for p in range(n):
        s,i=scan(z,ALL,fr,p,name)
        J=.5*i.transpose(0,2,1)@(dz@i)
        r[p]=np.sum(abs(pack(J))**2,axis=1)/SIG**2
    return r.ravel()
def load_tone(name,fr):
    return np.load(TMP/f'oracle_{name}_{round(fr*1000)}.npz')
def one(name,fr):
    start=d.clock()
    m=model('S2' if name=='S3' else name,fr)
    X,ids=cases()
    z0=m[0]
    z,dz=map(np.stack,zip(*(zproj(m,x) for x in X)))
    pick,inc=design_D(name,fr,m)
    pilot=pick[:PILOT]
    c,r=ALL[pilot%N],pilot//N
    s0=scan(z0,c,fr,r,name)[0]
    s=np.stack([scan(zj,c,fr,r,name)[0]-s0 for zj in z[-M:]])
    values=np.stack([get_B(name,fr,v,dv) for v,dv in zip(z,dz)])
    # Chain and nonlinear central check on the known ball.
    t=1e-4
    zp=zproj(m,X[0]*(1+t))[0]
    zm=zproj(m,X[0]*(1-t))[0]
    sp=scan(zp,c,fr,r,name)[0]
    sm=scan(zm,c,fr,r,name)[0]
    fd=np.sum(abs((sp-sm)/(2*t))**2,axis=1)/SIG**2
    err=d.rel(fd,values[0,pilot])
    assert err<1e-5,err
    route=routes(name,fr)
    best=values.argmax(axis=1)
    out=dict(Z=z,dZ=dz,Z0=z0,x=X,ids=ids,emptyD=pick,logdet_increments=inc,
             pilot_wave=s,pilot_base=s0,top=best,b_route=values.reshape(len(X),route,N).max(axis=2),
             top_code=values.reshape(len(X),route,N).argmax(axis=2),fd=err)
    path=TMP/f'oracle_{name}_{round(fr*1000)}.npz'
    np.savez(path,**out,all_b=values)
    np.savez_compressed(OUT/path.name,**out)
    rec=dict(design=name,GHz=fr,targets=len(ids),state_count=N*route,fd_error=err,**d.runtime(start))
    print(rec,flush=True)
    return rec
def probe(name):
    fs=[load_tone(name,fr) for fr in FS]
    pilots=np.stack([a['pilot_wave'] for a in fs]).transpose(1,0,2,3).reshape(M,-1)
    B=np.stack([a['all_b'][-M:,:][:,a['emptyD']] for a in fs])
    pick=np.stack([a['top'][-M:] for a in fs])
    best_static=np.array([a['all_b'][-M:].mean(axis=0).argmax() for a in fs])
    val=np.stack([a['all_b'][-M:,:][:,bp] for a,bp in zip(fs,pick)])
    same=np.stack([a['all_b'][-M:,:][:,bp] for a,bp in zip(fs,best_static)])
    total_static=same.sum(0)*K
    optimal=total_static.mean()
    free=val.sum(0).diagonal()*K
    dpol=B.sum((0,2))
    head=B[:,:,:PILOT].sum((0,2))
    tail=val.sum(0)*(K-PILOT)
    perfect=head+tail.diagonal()
    rng=np.random.default_rng(261213071)
    z=rng.standard_normal((M,TRIALS,pilots.shape[1]))+1j*rng.standard_normal((M,TRIALS,pilots.shape[1]))
    templates=pilots/la.norm(pilots,axis=1)[:,None]
    gram=templates@templates.conj().T
    rows=[]
    details={}
    truth=np.arange(M)[:,None]
    for mult in [.25,1,4,16,64]:
        y=pilots[:,None,:]+z*(SIG*mult)
        scores=(y@templates.conj().T).real
        # positive amplitude GLRT, ties including all nonpositive correlations distributed uniformly
        predict=np.argmax(scores,axis=-1)
        tie=(scores.max(axis=-1)<=0)
        predict[tie]=rng.integers(0,M,size=int(tie.sum()))
        correct=predict==truth
        acc=correct.mean()
        conf=np.stack([np.bincount(r,minlength=M) for r in predict])
        actual=head[:,None]+tail[truth,predict]
        assert (actual<=perfect[:,None]*(1+1e-10)).all()
        miss=~correct
        # Average local Fisher first, then take square root. Include a distinct reciprocal risk.
        achieved=actual.mean()/optimal
        rows.append(dict(design=name,sigma_scale=mult,locations=M,rep=TRIALS,hits=int(correct.sum()),
             misses=int(miss.sum()),accuracy=acc,avg_pilot_D=la.norm(pilots,axis=1).mean()/SIG/mult,
             G_pure_oracle=free.mean()/optimal,G_after_pilot=perfect.mean()/optimal,G_real=achieved,
             snr_ratio=np.sqrt(achieved),G_real_vs_D=actual.mean()/dpol.mean(),
             G_D_static=dpol.mean()/optimal,mean_miss_G=float(actual[miss].mean()/optimal) if miss.any() else '',
             reciprocal_cost=(1/actual).mean()/(1/total_static).mean(),avg_best_static=optimal/mult**2,
             avg_best_oracle=free.mean()/mult**2,avg_scaled_actual=actual.mean()/mult**2,
             min_case_ratio=float(np.min(actual.mean(axis=1)/total_static))))
        details['conf_'+str(mult)]=conf
    np.savez_compressed(OUT/f'probe_{name}.npz',templates=pilots,gram=gram,
                        gain_by_selected=val,static_by_selected=same,emptyD=B,best_static=best_static,
                        best_by_target=pick,**details)
    return rows
def summarize(name,actual):
    fs=[load_tone(name,fr) for fr in FS]
    ids=fs[0]['ids']
    dvals=np.stack([a['all_b'][:,a['emptyD']] for a in fs])
    maxb=np.stack([a['all_b'].max(axis=1) for a in fs])
    top=np.stack([np.partition(a['all_b'],-K,axis=1)[:,-K:].mean(axis=1) for a in fs])
    same=sum(a['all_b'].reshape(len(ids),-1,N).max(axis=1) for a in fs)
    no_route=sum(a['all_b'][:,:N] for a in fs)
    repeat=maxb.sum(0)*K
    dsum=dvals.sum(axis=(0,2))
    if actual:
        main=[]
        for a0,fr in zip(fs,FS):
            c,r,w=hw.plan(name,fr)
            idx=c.astype(int)@(3**np.arange(7,-1,-1))+N*r.astype(int)
            assert np.all((idx>=0)&(idx<routes(name,fr)*N))
            assert abs(w.sum()-K)<1e-8 and np.min(w)>0
            main.append(a0['all_b'][:,idx]@w)
        flat=np.sum(main,axis=0)
    rows=[]
    for j,case in enumerate(ids):
        rec=dict(design=name,target=case,units='Fisher',empty_D=dsum[j],best_repeat=repeat[j],
                 best_distinct=K*top[:,j].sum(),common_code_route_free=K*same[j].max(),
                 common_code_no_route=K*no_route[j].max(),
                 ratio_repeat_D=np.sqrt(repeat[j]/dsum[j]),
                 ratio_distinct_D=np.sqrt(K*top[:,j].sum()/dsum[j]),
                 ratio_common_D=np.sqrt(K*same[j].max()/dsum[j]),
                 ratio_route_fixed=np.sqrt(repeat[j]/(K*sum(a['all_b'][j,:N].max() for a in fs))))
        if actual:
            rec.update(plan_info=flat[j],ratio_repeat_plan=np.sqrt(repeat[j]/flat[j]))
        rows.append(rec)
    return rows
def run(name,actual=False):
    start=d.clock()
    if not actual:
        stats=[one(name,fr) for fr in FS]
        outcsv('scan_'+name,stats)
        probes=probe(name)
        outcsv('probe_'+name,probes)
        print('nominal',probes[1],flush=True)
    rows=summarize(name,actual)
    outcsv(('oracle_' if actual else 'oracle_pre_')+name,rows)
    print([(row['target'],round(row['ratio_repeat_D'],4),round(row['ratio_route_fixed'],4)) for row in rows[:7]],flush=True)
    write_cost(start,('plan_' if actual else 'oracle_')+name)
if __name__=='__main__':
    for name in ['S1','S2','S3']:
        if len(sys.argv)==1 or name in sys.argv[1:] or 'all' in sys.argv:
            run(name,actual='plan' in sys.argv)
