"""Material and complex-wave evaluation, only after the common nominal blind seal."""
from pathlib import Path
import csv,sys,os,math
from functools import lru_cache
import numpy as np,scipy.linalg as la
import design as d,hardware as h,acquire,model,instrument as ins,invert as v
ARMS=['S1','S2','S3','VV']
def seal():
    # The anonymous main-set held predictions are formed only after all solicited estimates exist.
    for arm in ARMS:
        for loss in ['primary']+([] if arm=='VV' else ['square','half','double']):
            for j in range(8):
                assert v.fitpath(arm,'main','new',loss,'empty',j).is_file()
def datafolder(arm,env,key,loss,cal):
    return v.fitpath(arm,env,key,loss,cal,0).parent
def extent(vv,ref):
    n=vv.shape[0]
    m=d.geometry(vv,ref)
    bar=d.resample(ref,n)
    m.update(projection=d.geometry(bar,ref)['rel'],proj_err=d.rel(vv,bar),proj_iou=d.geometry(vv,bar)['IoU'])
    p,k=d.grid(n);pr,kr=d.grid(ref.shape[0])
    a=(p.T@vv.ravel())/max(1e-12,vv.sum());b=(pr.T@ref.ravel())/ref.sum()
    m.update(centroid_mm=la.norm(a-b)*(299792458./3e6),peak=vv.max(),mass=vv.mean()/ref.mean())
    return m
def read(z,f):
    if f==3.:return h.read(z,f)[np.ix_(d.hidden,d.hidden)][np.triu_indices(8)]
    return h.read(z,f)[np.triu_indices(12)]
def truth_wave(arm,env,key,f):
    raw=np.load(acquire.file(arm,ins.physical(env),key,f))
    return np.stack([read(z,f) for z in raw['z']])-read(raw['blank'],f)
def waveerr(A,B,eps,label):
    nm=la.norm(B)
    return {label:d.rel(A,B),label+'_abs':d.rms(A-B),label+'_ref':d.rms(B),label+'_obs':d.rel(A,B+eps),label+'_sigma':la.norm(A-B-eps)/h.SIG/np.sqrt(2*len(B))}
def summarize(arm,env,key,loss,cal,check=False):
    src=datafolder(arm,env,key,loss,cal)
    X,ids=acquire.truth(key)
    sols=[dict(np.load(src/f'{k+1:02d}.npz')) for k in range(len(X))]
    xs=np.stack([u['x'] for u in sols]);n=round(xs.shape[-1]**(1/3))
    m=ins.metal(arm)
    rows=[]
    for j,(x,ref,q) in enumerate(zip(xs,X,sols)):
        size=np.array(q['hist'])
        rows.append(dict(arm=arm,env=env,cohort=key,loss=loss,cal=cal,id=str(ids[j]),n=n,
            **extent(x.reshape([n]*3),ref),training=np.linalg.norm(q['raw'])/40,
            nfev=len(size),accepted=int(size[:,4].sum()),stop=str(q['stop']),cost=float(q['cost']),kkt=float(q['kkt']),
            residual=float(size[:,6].max()),wall=float(q['sec']),cpu=float(q['cpu']),peakMiB=float(q['MiB']),prefix=float(q['setup_sec'])))
    pred={};st=d.clock()
    for f,hh in [(3.,'H'),(h.TEST,'O')]:
        rng=np.random.default_rng(13122027+round(f*1000)+(dict(new=381,old=0,confirm=976)[key]))
        common=truth_wave('S1','main',key,f)
        own=truth_wave(m,env,key,f)
        noise=h.SIG*(rng.normal(size=common.shape)+1j*rng.normal(size=common.shape))
        for flag,nom,true,lev in [('common','S1',common,'main'),('own',m,own,env if cal=='known' and env in ('coarse','fine') else 'main')]:
            if flag=='own' and m=='S1' and lev=='main' and cal!='survey':estimated=pred[hh]
            else:
                if flag=='own' and cal=='survey':
                    import metrology
                    a=metrology.asbuilt(arm,env,f)
                else:a=model.model(nom,f,n,lev)
                estimated=np.array([read(v.wave(a,x)[0],f)-read(a[0],f) for x in xs])
                del a
            name=hh if flag=='common' else hh+'_own'
            pred[name]=estimated
            for j,y in enumerate(estimated):
                rows[j].update(waveerr(y,true[j],noise[j],name))
    for row in rows:
        row['dual']=int(row['H']<=.10 and row['O']<=.10)
        row['dual_own']=int(row['H_own']<=.10 and row['O_own']<=.10)
        row['image']=int(row['rel']<=.45 and row['IoU']>=.65)
        row['all']=row['dual']*row['image']
        row['all_own']=row['dual_own']*row['image']
    if check:
        old=np.load(src/'reads.npz')
        for k in pred:np.testing.assert_allclose(pred[k],old[k],atol=3.e-10,rtol=2e-7)
        prev=list(csv.DictReader((src/'scores.csv').open()))
        for k in ['rel','IoU','H','O','H_own','O_own','inside','bg_rms']:
            np.testing.assert_allclose([r[k] for r in rows],[float(r[k]) for r in prev],rtol=2e-6,atol=2e-8)
    else:
        np.savez_compressed(src/'reads.npz',**pred,**d.runtime(st))
        d.table(src/'scores.csv',rows)
    return rows
def conds():
    for p in sorted((d.DATA/'fits').glob('*')):
        if not p.is_dir():continue
        c=p.name.split('_')
        if len(c)==5 and len(list(p.glob('??.npz')))==(6 if c[2]=='old' else 8):yield c
def batch(only='all'):
    seal()
    for c in conds():
        if only!='all' and c[1]!=only:continue
        if c[2]=='confirm' and len(list((d.ROOT/'shape/data').glob('S*_confirm/??.npz')))<24:continue
        path=datafolder(*c)/'scores.csv'
        if path.exists():continue
        rows=summarize(*c)
        print(c,'L2,IoU,H,O,Hown,Oown',np.round([np.median([r[k] for r in rows]) for k in ['rel','IoU','H','O','H_own','O_own']],5),'all',sum(r['all'] for r in rows),flush=True)
def reduce():
    result=[];samples=[];pairs=[];chunks={}
    for a,e,t,l,c in conds():
        p=datafolder(a,e,t,l,c)
        if not (p/'scores.csv').exists():continue
        rows=list(csv.DictReader((p/'scores.csv').open()))
        for r in rows:
            for k in r:
                if k not in ('arm','env','cohort','loss','cal','id','stop'):r[k]=float(r[k])
        samples+=rows
        chunks[(a,e,t,l,c)]=rows
        b=dict(arm=a,env=e,cohort=t,method=l,cal=c)
        result.append(dict(**b,n=len(rows),**{k:np.median([r[k] for r in rows]) for k in ['rel','IoU','inside','bg_rms','projection','proj_err','proj_iou','mass','training','H','O','H_own','O_own','H_abs','O_abs','H_obs','O_obs','H_sigma','O_sigma','nfev','kkt']},**{k:int(sum(r[k] for r in rows)) for k in ['dual','image','all','dual_own','all_own']},limits=sum(r['stop']=='limit' for r in rows),cpu=sum(r['cpu'] for r in rows),wall=sum(r['wall'] for r in rows),MiB=max(r['peakMiB'] for r in rows),maxerr=max(r['residual'] for r in rows)))
    for k,rs in chunks.items():
        a,e,t,l,c=k
        for ref in ('S1','VV','S2'):
            k2=(ref,e,t,l,c)
            if ref==a or k2 not in chunks:continue
            vs=chunks[k2]
            assert [r['id'] for r in rs]==[r['id'] for r in vs]
            keys=['rel','IoU','H','O','H_own','O_own']
            D=np.array([[r[f]-v[f] for f in keys] for r,v in zip(rs,vs)])
            yes=D*np.array([1,-1,1,1,1,1])<0
            same=yes[:,:4].all(1);own=yes[:,[0,1,4,5]].all(1)
            pairs.append(dict(arm=a,base=ref,env=e,cohort=t,method=l,cal=c,
                 **{f:int(n) for f,n in zip(keys,yes.sum(0))},joint=int(same.sum()),own=int(own.sum()),
                 failures=' '.join(r['id'] for r,b in zip(rs,same) if not b),
                 **{'delta_'+f:x for f,x in zip(keys,np.median(D,0))}))
    for name,table in [('summary',result),('samples',samples),('pairs',pairs)]:
        if table:d.table(d.DATA/(name+'.csv'),table)
if __name__=='__main__':
    if '--reduce' not in sys.argv:batch(sys.argv[1] if len(sys.argv)>1 else 'all')
    reduce()

