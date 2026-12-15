"""A4 offline reader. Only load unobserved waves and contrasts after fitting."""
from itertools import combinations,product
from time import perf_counter
from pathlib import Path
import numpy as np
from numpy.linalg import norm
from scipy.ndimage import label
from resolution import (fld,FREQ,Q,SNR,IDS,NAMES,LARGE,SMALL,FINE,
                        data,read8)
from objects3 import score as compare,project

def readfine(out,n,key,method):
    with np.load(out/('fit%d'%n)/(key+'_'+method+'.npz')) as d:
        idx=int(d['idx'][0])
        elapsed=d['clock'][:,-1]
        train=d['raw'][:,0]
        assert np.all(np.diff(elapsed)>=0.) and np.all(d['error']<=1.e-7)
        assert idx==np.argmin(train[elapsed<=d['cap']])
        assert np.array_equal(d['states'][idx,0],d['x'][0])
        warm=project(read8(out,key,method)['x'],n).ravel()
        np.testing.assert_allclose(warm,d['states'][0,0],rtol=1.e-12,atol=2.e-12)
        return dict(x=d['x'][0].reshape(n,n,n),wall=float(d['wall']),cap=float(d['cap']),
                    train=float(train[idx]),warm_train=float(train[0]),idx=idx,
                    stop=str(d['stop'][0]),count=len(elapsed),batch=1,
                    max_err=float(d['error'].max()))

def top(x,th):
    # Induced cubical complex on occupied lattice sites.
    active=x>=th
    comp=int(label(active)[1])
    holes=int(label(~np.pad(active,1),structure=np.ones((3,)*3,int))[1])-1
    eu=int(active.sum())
    for k in range(1,4):
        for axes in combinations(range(3),k):
            cuboid=active
            for axis in axes:
                end=cuboid.shape[axis]-1
                cuboid=np.take(cuboid,np.arange(end),axis=axis)&np.take(cuboid,np.arange(1,end+1),axis=axis)
            eu+=(-1 if k%2 else 1)*int(cuboid.sum())
    tunnels=comp+holes-eu
    if tunnels<0: raise ArithmeticError((comp,holes,eu))
    return dict(components=comp,tunnels=tunnels,cavities=holes)

def valley(x):
    m=len(x)//2
    mass=np.sum(x,axis=(1,2))
    den=min(mass[:m].max(),mass[m:].max())
    return mass[m-1:m+1].mean()/den if den>0 else np.nan

def visibility(z,key,x,y):
    for tag,v in [('true_',y),('best_l2_',project(y,len(x))),('',x)]:
        for suffix,th in [('',.30),('_half',y.max()/2)]:
            for a,b in top(v,th).items():
                z[tag+a+suffix]=b
        if key in ('s02','s03','s04'):
            z[tag+'valley']=valley(v)

def solve_all(out,n,cases):
    from resolution_solver import Dyad,rt,sync
    root=out/'audit'
    root.mkdir(parents=True,exist_ok=True)
    pending=[(key,m,d) for key,m,d in cases if not (root/('%s_n%d_%s.npz'%(key,n,m))).exists()]
    if not pending: return
    reads=[[] for _ in pending]
    logs=[[] for _ in pending]
    ticks=[]
    # Stream one tone at a time, with the two open receivers only in this step.
    sync();t0=perf_counter()
    for j,raw in enumerate(fld.cavity(n,Q,f=FREQ,level=0)):
        core=Dyad(raw,False)
        del raw
        sync();ticks.append(perf_counter()-t0)
        for i,(key,m,d) in enumerate(pending):
            sync();t0=perf_counter()
            X=rt(d['x'].ravel()).repeat_interleave(3)[:,None]*complex(fld.loss(FREQ)[j])
            W,err,k=core.field(X)
            T=(core.D[:,:16]+core.B.mT@(X*W)).cpu().numpy()
            reads[i].append(T)
            logs[i].append([FREQ[j],float(err),k,perf_counter()-t0])
        del core
        print('audited',n,j,flush=True)
        t0=perf_counter()
    for (key,m,d),T,r in zip(pending,reads,logs):
        np.savez_compressed(root/('%s_n%d_%s.npz'%(key,n,m)),x=d['x'],T=T,audit=r,
                            setup=ticks,batch=len(pending))

def grade(out,n,key,m,d):
    with np.load(out/'truth'/(key+'.npz')) as tr:
        y=tr['x'];true=tr['T'];blank=tr['T0'];seed=int(tr['seed'])
        acq=float(tr['wall']);solve_err=tr['audit'][:,1].max()
    with np.load(out/'audit'/('%s_n%d_%s.npz'%(key,n,m))) as a:
        T=a['T']
        assert np.array_equal(a['x'],d['x'])
        replay_err=float(a['audit'][:,1].max())
        replay_wall=float(a['audit'][:,3].sum())
    x=d['x']
    row=dict(key=key,target=NAMES[key],n=n,method=m,
             oid='vpd_a4_'+key+'_Q300_S60_F16',
             **{k:v for k,v in d.items() if k!='x'},acq=acq,solve_err=solve_err,
             replay_err=replay_err,replay_wall=replay_wall)
    row.update(compare(x,y))
    row['excess']=np.sqrt(max(0.,row['fine_rel']**2-row['floor']**2))
    if n!=8:
        previous=read8(out,key,m)
        row['coarse_batch_wall']=previous['wall']
        row['warm_rel']=compare(project(previous['x'],n),y)['fine_rel']
    visibility(row,key,x,y)
    acquired=data(out,[key])[0]
    row['replay_train']=norm(fld.cal(T[:-1])-acquired)/norm(acquired-fld.cal(blank[:-1]))
    np.testing.assert_allclose(d['train'],row['replay_train'],rtol=5.e-6,atol=3.e-6)
    row['clean']=norm(T[:-1,:16]-true[:-1,:16])/norm(true[:-1,:16]-blank[:-1,:16])
    for j,(tag,idx) in enumerate([('H1',np.s_[:-1,16:]),('H2',np.s_[-1,:16])],1):
        a=T[idx];b=true[idx];bg=blank[idx]
        noisy=fld.noise(b,bg,SNR,seed+j*313)
        row[tag]=norm(a-b)/norm(b-bg)
        row[tag+'_noisy']=norm(a-noisy)/norm(noisy-bg)
        row[tag+'_total']=norm(fld.GAIN*(a-b))/norm(fld.GAIN*b if j==1 else fld.cal(b))
    row['waves']=int(row['H1']<.30 and row['H2']<.30)
    row['passed']=int(row['waves'] and row['fine_rel']<.50 and row['fine_iou']>.50)
    row['projected']=int(row['waves'] and row['rel']<.50 and row['iou']>.50)
    return row

def score(out,mode='score'):
    batches={8:[(key,m,read8(out,key,m)) for key,m in product(IDS,SMALL)]}
    if mode!='score8':
        for n in [12,16]:
            batches[n]=[(key,m,readfine(out,n,key,m)) for key,m in product(LARGE,FINE)]
    if mode!='tables':
        for n,b in batches.items(): solve_all(out,n,b)
    rows=[grade(out,n,k,m,v) for n,b in batches.items() for k,m,v in b]
    fld.save_csv(out/('resolution8.csv' if mode=='score8' else 'resolution.csv'),rows)
    for r in rows:
        print(r['key'],r['method'],r['n'],*[round(r[x],4) for x in
        ('floor','fine_rel','fine_iou','H1','H2','passed')],flush=True)
