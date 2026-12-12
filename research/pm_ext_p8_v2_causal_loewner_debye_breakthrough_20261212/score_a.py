"""Only after the complete seal. Independent, direct pole evaluation and modal zeros."""
from pathlib import Path
from time import perf_counter, process_time
import csv,json
import numpy as np
from scipy.linalg import eigvals
from make_challenge import NAMES,MODES,truth,HERE,RUN,net,NEW
from a_model import mode_metrics,vf,evaluate
OUT=HERE/'evidence'
F=np.linspace(.5,4,14001)
YIDX=np.arange(0,14001,100)
IGAP=np.arange(14001)%100!=0
METHODS=('local','band','v1','minimal','robust','hsv_only','bic_only')
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def store(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def norm(x):
    return np.sqrt(np.sum(x.real**2+x.imag**2,axis=(-1,-2)))
def upper(x):
    i,j=np.triu_indices(x.shape[-1])
    return x[...,i,j]
def sym(x,n):
    out=np.empty((*x.shape[:-1],n,n),complex)
    i,j=np.triu_indices(n)
    out[...,i,j]=out[...,j,i]=x
    return out
def unwrap(poles,c):
    # columns of R are exact complex upper-triangular residues
    p,r=[],[]
    k=3
    for a in poles:
        assert a.real<0 and a.imag>=0
        if a.imag==0:
            p.append(a);r.append(c[k])
            k+=1
        else:
            t=c[k]+1j*c[k+1]
            k+=2
            p.extend([a,a.conjugate()]);r.extend([t,t.conjugate()])
    assert k==len(c)
    return np.array(p,complex),np.array(r,complex).reshape(-1,c.shape[1])
def direct(c,poles,n,f=F):
    s=1j*np.asarray(f).reshape(-1,1)
    p,r=unwrap(poles,c)
    v=c[0]+c[1]*s+c[2]/s+(1/(s-p))@r
    return sym(v,n)
def interp(q):
    t=np.arange(14001)/100
    k=np.minimum(139,t.astype(int));a=(t-k)[:,None,None]
    return q[k]*(1.-a)+q[k+1]*a
def zeros(c,poles,ch):
    p,r=unwrap(poles,c)
    res=r[:,ch]
    if c[2,ch]!=0:
        p=np.r_[p,0j];res=np.r_[res,c[2,ch]]
    mask=abs(res)>0
    p,res=p[mask],res[mask]
    n=len(p)
    # Z(s)=sE-A.  Its scalar Schur complement is the selected entry of U.
    pair=np.zeros((n+1,n+1),complex)
    pair[:n,:n]=np.diag(p)
    pair[:n,-1]=1.
    pair[-1,:n]=-res
    pair[-1,-1]=-c[0,ch]
    diag=np.diag(np.r_[np.ones(n),c[1,ch]])
    z=eigvals(pair,diag)
    return z[np.isfinite(z)]
def poles_and_zeros(name,m,z,scale):
    n=int(z['n'])
    c,p=z[m+'_coeff'],z[m+'_poles']
    I,J=np.triu_indices(n)
    rows=[]
    for info in mode_metrics(p,c,n,scale):
        k=info['start']
        a=c[k]+(1j*c[k+1] if info['size']==2 else 0.)
        ch=int(np.argmax(abs(a)))
        zz=zeros(c,p,ch)
        pole=p[info['i']]
        near=zz[np.argmin(abs(zz-pole))] if len(zz) else complex(np.nan,np.nan)
        rows.append(dict(object=name,method=m,**info,port1=I[ch]+1,port2=J[ch]+1,
                         re_zero=near.real,im_zero=near.imag,distance=abs(near-pole),distance_damping=abs(near-pole)/info['damping']))
    return rows
def gap_stats(values):
    # Mid-cell excess of the *error* norm over the linear envelope of the two sampled errors.
    a=values[YIDX]
    b=values[:-1].reshape(-1,100).max(axis=1)
    return max(0.,np.max(b-np.maximum(a[:-1],a[1:])))
def check_zero():
    # D=2 and 3/(s+1) have their zero at -2.5.
    c=np.array([[2.],[0.],[0.],[3.]])
    np.testing.assert_allclose(zeros(c,[-1.+0j],0),[-2.5])
    c=np.array([[2.],[.03],[.4],[3.],[.045],[-.012]])
    p=[-1.+0j,-.013+2.34j]
    z=zeros(c,p,0)
    np.testing.assert_allclose(direct(c,p,1,z/1j),0,atol=1e-9)
def analyze(key,q,bg,held):
    token=key['token']
    with np.load(RUN/'predictions'/(token+'.npz')) as h:
        z={k:h[k] for k in h.files}
    n=int(z['n'])
    np.testing.assert_allclose(z['frequency_hz'],F[YIDX]*1e9,rtol=1e-14)
    assert n==int(key['ports'])
    scale=np.median(norm(z['local_q']))
    target=norm(q-bg)
    assert np.all(target>1e-12)
    obs,kind=key['object'],key['mode']
    true=set(int(x) for x in key['bins'].split(',') if x)
    detected=set(np.flatnonzero((z['phase_rad']!=0)|z['dropped']).tolist())
    d=dict(token=token,object=obs,mode=kind,panel=key['panel'],n=n,shift=int(z['shift_bins']),
           spins=int(np.count_nonzero(z['phase_rad'])),omitted=int(z['dropped'].sum()),
           anticipated=len(true),spotted=len(true&detected),extra=len(detected-true),
           hit_shift=int(kind=='shift' and abs(int(z['shift_bins']))==1),
           ab_multi=int(np.count_nonzero(z['ab_roots']>1)),bad_chart=int(np.count_nonzero(~np.array(z['chart_ok'],bool))))
    scores=[];pz=[]
    for m in METHODS:
        a=z[m+'_q']
        row=dict(**d,method=m)
        valid=True
        if m in ('local','band'):
            y=interp(a);row['order']=''
        else:
            c,p=z[m+'_coeff'],z[m+'_poles']
            y=direct(c,p,n)
            cert=vf.audit(p,c,n)[0]
            valid=cert['certified'] and np.all(p.real<0)
            row.update(order=int(z[m+'_order']),**cert)
            u=z[m+'_pre_coeff']
            un=100*norm(direct(u,p,n)-q)/target
            row.update(pre_dense_pct=un.max(),pre_sample_pct=un[YIDX].max(),pre_pr=int(vf.audit(p,u,n)[0]['certified']))
            if kind=='clean':
                pz.extend(poles_and_zeros(obs,m,z,scale))
                np.testing.assert_allclose(evaluate(z,m,F),y,atol=1e-9,rtol=1e-10)
        if not np.isfinite(y).all():
            row.update(sample_pct=np.inf,dense_pct=np.inf,pass5=0,pass2=0,pass15=0)
            scores.append(row);continue
        np.testing.assert_allclose(y[YIDX],a,atol=2e-9,rtol=1e-10)
        err=100*norm(y-q)/target
        top=err.max()
        row.update(sample_pct=err[YIDX].max(),dense_pct=top,off_pct=err[IGAP].max(),excess_pct=gap_stats(err),
                   rms_pct=np.sqrt(np.mean(err**2)),worst_GHz=F[err.argmax()],pass5=int(valid and top<=5.),
                   pass2=int(valid and top<2.),pass15=int(valid and top<1.5),max_eig_floor_deficit=max(0.,-np.linalg.eigvalsh(y.real)[:,0].min()))
        if m+'_x' in z:
            e=100*norm(z[m+'_x']-held)/norm(held)
            row.update(x_pct=e.max(),x1=e[0].max(),x2=e[1].max(),x3=e[2].max())
        scores.append(row)
    return scores,pz,{m:z[m+'_q'] for m in METHODS}
def main():
    check_zero()
    seal=json.loads((RUN/'sealed.json').read_text())
    entries=read('a_observations.csv')
    assert len(entries)==seal['N']==176 and set(seal['ids'])=={r['token'] for r in entries}
    assert all((RUN/'predictions'/(r['token']+'.npz')).exists() for r in entries)
    start,begin=perf_counter(),process_time()
    rows=[];pz=[];noise=[];obj=[]
    for name in NAMES:
        q,bg=truth(name,F*1e9)
        with np.load(RUN/'vault'/(name+'.npz')) as h:
            x=h['x']
            for y,k in [(q,'q'),(bg,'bg')]:np.testing.assert_allclose(y[YIDX],h[k],rtol=1e-11,atol=1e-12)
        repeats=[]
        sub=[r for r in entries if r['object']==name]
        assert sorted(r['mode'] for r in sub)==sorted(MODES)
        for key in sub:
            a,b,z=analyze(key,q,bg,x)
            rows+=a;pz+=b
            if key['mode']=='clean' or key['mode'].startswith('thermal'):repeats.append(z)
        for m in METHODS:
            Q=np.stack([v[m] for v in repeats])
            q0=q[YIDX];den=norm(q0-bg[YIDX])
            bias=100*norm(Q.mean(0)-q0)/den
            dev=100*norm(Q-Q.mean(0))/den
            noise.append(dict(object=name,panel=sub[0]['panel'],method=m,
                      scatter=np.sqrt(np.mean(dev**2)),bias=np.sqrt(np.mean(bias**2)),
                      total=np.sqrt(np.mean((100*norm(Q-q0)/den)**2))))
        obj.append(dict(object=name,min_q=np.linalg.eigvalsh(q.real)[:,0].min(),
                        min_bg=np.linalg.eigvalsh(bg.real)[:,0].min(),min_contrast=norm(q-bg).min(),
                        max_reciprocity=norm(q-q.transpose(0,2,1)).max()))
        print(name,round(perf_counter()-start,1),flush=True)
    groups=[]
    for panel in ('old','blind','all'):
        for mode in MODES+['repeats']:
            for m in METHODS:
                r=[t for t in rows if (panel=='all' or t['panel']==panel) and t['method']==m and
                    (t['mode']==mode or (mode=='repeats' and t['mode'].startswith('thermal')))]
                assert len(r)==({'all':22,'old':12,'blind':10}[panel])*(3 if mode=='repeats' else 1)
                g=dict(panel=panel,mode=mode,method=m,observations=len(r))
                for k in ['pass5','pass2','pass15']:g[k]=sum(t[k] for t in r)
                for k in ['sample_pct','dense_pct','x_pct','pre_dense_pct','excess_pct']:
                    v=[t[k] for t in r if k in t]
                    if v:
                        g['max_'+k]=max(v);g['median_'+k]=np.median(v)
                g['worst']=max(r,key=lambda t:t['dense_pct'])['object']
                groups.append(g)
    store('a_scores.csv',rows);store('a_modal.csv',pz);store('a_scatter.csv',noise)
    store('a_groups.csv',groups);store('a_truth.csv',obj)
    net.write_csv(OUT/'a_score_cost.csv',[dict(wall_s=perf_counter()-start,cpu_s=process_time()-begin)])
    for g in groups:
        if g['panel']=='all' and g['method'] in ('v1','minimal','robust'):
            print(g['mode'],g['method'],g['pass5'],round(g['max_dense_pct'],4),g['worst'])
if __name__=='__main__':main()
