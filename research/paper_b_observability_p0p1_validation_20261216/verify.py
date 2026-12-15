"""Offline evidence checks. Does not run acquisition or change fitted end points."""
from evaluate import locked,reference
from spectra import dataset,inputs,fieldpath,STORE,jb
from study import *
from functools import lru_cache
def line(rows,name,count,gap,tol):
    print(name,count,gap,'<=',tol,flush=True)
    assert count and np.isfinite(gap) and gap<=tol,name
    rows.append(dict(quantity=name,checks=count,max_absolute=float(gap),tolerance=tol))
def maxabs(x):return float(np.max(np.abs(x)))
@lru_cache(None)
def setup(n):
    return [cfg(n,f) for f in h.FS]
def readport(z,l,ix):
    x=np.linalg.inv(z+np.eye(12)*l[:,:,None])
    return (np.eye(4)-100*x[np.arange(20)[:,None,None],ix[:,:,None],ix[:,None,:]])[:,h.U[0],h.U[1]]
def clean(n,f,err):
    code,r,w=plan(n,f)
    assert max(r)==min(r)==0 and abs(sum(w)-20)<1e-8
    bank=np.full((20,12),2 if f<3.01 else (1 if f<3.4 else 0));bank[:,d.hidden]=code
    e=err[np.arange(12)[None,:],bank]
    l=h.components(f)[bank]
    l+=l.real*.1*e[:,:,0]
    g=np.exp(1j*np.deg2rad(e[:,:,1]));refl=g*(l-50)/(l+50)
    l[:,d.hidden]=50*((1+refl)/(1-refl))[:,d.hidden]
    l[:,d.active]+=50
    z=g[:,d.active]
    return l,h.ROUTES[r],z[:,h.U[0]]*z[:,h.U[1]]
def scored(rows):
    recs=locked()
    with np.load(WORK/'truth/inputs.npz') as src:
        X=src['x'];E=src['elec'];noise=src['noise']
        assert np.max(abs(E))<=1 and np.max(abs(src['moves']))<=1
    ref={k:reference(f) for k,f in zip(['H','O'],(3.,3.6))}
    Y={};steps=[];readmax=0
    for n,a in cases():
        Y[n,a]=np.load(legal(n,a))['y']
        for k,f in enumerate(h.FS):
            l,ix,phi=clean(n,f,E[a])
            with np.load(WORK/'waves'/f'{seq(n,a)}_{round(f*1000)}.npz') as g:
                s0=readport(g['blank'],l,ix)
                steps.append(max(g['err']))
                y=np.array([readport(z,l,ix)-s0 for z in g['z']])*phi
                y+=noise[a,:,k]/np.sqrt(plan(n,f)[-1])[None,:,None]
                readmax=max(readmax,maxabs(y-Y[n,a][:,k]))
    line(rows,'withheld acquisition residual',10*len(steps),max(steps),1e-9)
    line(rows,'paired noisy complex waves',len(cases())*8000,readmax,1e-9)
    t=cb.csvread(DATA/'all_estimates.csv');idx={r['path']:r for r in t}
    assert len(idx)==len(t)==len(recs)
    err=ex=held=rr=0
    blanks={n:[np.load(WORK/'waves'/f'{seq(n,0)}_{round(f*1000)}.npz')['blank'] for f in h.FS] for n in LAYOUTS}
    for rec in recs:
        r=idx[rec['path']];n,a,j=rec['layout'],rec['assembly'],rec['target']-1
        if n==VV:n='S1'
        with np.load(WORK/r['path']) as q:
            x=q['x'].reshape(8,8,8);b=X[j];p=sum(b[i::2,k::2,l::2] for i in range(2) for k in range(2) for l in range(2))/8
            y=np.kron(x,np.ones((2,2,2)))
            iou=np.count_nonzero((y>=.30)&(b>=.30))/np.count_nonzero((y>=.30)|(b>=.30))
            floor=la.norm(b-np.kron(p,np.ones((2,2,2))))/la.norm(b)
            err=max(err,abs(iou-float(r['IoU'])),abs(la.norm(y-b)/la.norm(b)-float(r['rel'])),abs(floor-float(r['floor'])))
            ex=max(ex,abs(float(r['rel'])**2-float(r['floor'])**2-8*((x-p)**2).sum()/(b*b).sum()))
            raw=[]
            for i,(z,(l,ix,w,_)) in enumerate(zip(q['z'],setup(n))):
                z0=blanks[n][i]
                raw.append((readport(z,l,ix)-readport(z0,l,ix)-Y[n,a][j,i])*np.sqrt(w[:,None])/h.SIG)
            rr=max(rr,maxabs(raw-q['raw']),abs(la.norm(raw)/40-float(r['rms'])))
        with np.load(WORK/'held'/r['path']) as hw:
            for k in ('H','O'):
                z=ref[k][j];held=max(held,abs(la.norm(hw[k]-z)/la.norm(z)-float(r[k])))
    for name,value,tol in [('material and support',err,1e-10),('orthogonal decomposition',ex,1e-10),('terminal raw rows',rr,1e-7),('H and O relative errors',held,1e-10)]:
        line(rows,name,len(recs),value,tol)
    sr=cb.csvread(DATA/'results.csv')
    lookup={(r['layout'],r['target'],r['assembly'],r['strategy']):r for r in sr};n=0
    for (nm,j,a,s),r in lookup.items():
        if s!='switched':continue
        b=lookup[nm,j,a,'zero'];hit=float(b['rms'])>1.25
        assert r['method']==('soft' if hit else 'zero') and int(r['trigger'])==hit
        if not hit:assert b['path']==r['path']
        n+=1
    assert n==770 and len(lookup)==len(sr)==1760
    line(rows,'residual rule mismatches',n,0,0)
def bounds(rows):
    def indata(level,f,bg):
        if level=='RWG':
            cache=STORE/f'input_S1_{f}_{bg}.npz'
            if cache.is_file():return dict(np.load(cache))
            from spectra import oned
            data=inputs(oned('S1',level,f),bg)
            safe(cache,**data)
            return data
        fields={x:dict(np.load(fieldpath('S1',level,f,x))) for x in ('empty','sphere')}
        return inputs(fields,bg)
    mx=0.;checks=0;hits=0.
    seen={}
    for row in cb.csvread(DATA/'all_bounds.csv'):
        sol,bg,met=row['solver'],row['background'],row['method']
        p=STORE/f'{sol}_{bg}_bound'
        assert int(row['states'])==4*3**8
        lam={'known':-1,'removed':0,'soft':3}[row['assembly']]
        if met=='projector':
            o=np.load(p/f'ridge_{lam}.npz');X=o['X'];U=o['P']
            tr=U.shape[1];add=max(lam,0)*la.norm(X-X@U@U.T)**2
            blocks=[(X,U,1.)]
        elif met=='mixture':
            D=np.load(p/'mixture.npz')['D']
            D=(D+1.e-10*np.eye(512))/(1+2.e-10);assert la.eigvalsh(D)[[0,-1]].tolist()[0]>=-1e-12 and la.eigvalsh(D)[-1]<=1+1e-12
            tr=np.trace(D);add=0
        else:
            o=np.load(p/('dual_path_long.npz' if met.endswith('long') else 'dual_path.npz'));weights=np.arange(1,len(o['ranks'])+1,dtype=float);weights/=sum(weights)
            blocks=list(zip(o['xs'],np.split(o['vectors'],o['ranks'].cumsum()[:-1],axis=1),weights))
            tr=sum(w*U.shape[1] for X,U,w in blocks);add=0
        value=tr+add
        for i,f in enumerate(h.FS,1):
            key=sol,f,bg
            if key not in seen:seen[key]=indata(sol,f,bg)
            inp=seen[key];arg=int(row['arg_'+str(i)])
            m=jb.raw(f,inp,h.CODES[arg:arg+1])[0]
            A=m[:,:78]@inp['W']
            if met=='mixture':s=np.vdot(A,A-A@D).real
            else:
                s=0.
                for X,U,w in blocks:
                    z=A+m[:,78:]@X
                    s+=w*la.norm(z-z@U@U.T)**2
            mx=max(mx,abs(s-float(row['max_'+str(i)])))
            checks+=1;value+=20*s
        hits=max(hits,abs(value-float(row['bound'])))
        assert int(value+1e-6)==int(row['cap'])
    line(rows,'maximizing states recomputed',checks,mx,1e-7)
    line(rows,'upper bounds recomputed at stored maximizers',checks//4,hits,1e-6)
    spec=0.;nr=0
    for row in cb.csvread(DATA/'metrics.csv'):
        if row['assembly']!='known' or row['schedule']!='plan':continue
        q=dataset(row['layout'],row['solver'],'plan');bg=row['background']
        A=q[bg];a=A.reshape(len(A),64,8)
        odd=((a[:,:,:4]-a[:,:,4:][:,:,::-1])/np.sqrt(2)).reshape(len(A),256)
        for Y,tag,out in [(A,'total','rank'),(odd,'odd','odd')]:
            s=np.linalg.svd(Y,compute_uv=False)
            assert sum(s>=1)==int(row[out])
            spec=max(spec,maxabs(q[bg+'_'+tag]-s));nr+=1
    line(rows,'full and odd singular values',nr,spec,1e-7)
if __name__=='__main__':
    rows=[]
    if 'fields' not in sys.argv:scored(rows)
    if 'blind' not in sys.argv:bounds(rows)
    record('checks.csv' if len(sys.argv)==1 else sys.argv[1]+'_checks.csv',rows)
