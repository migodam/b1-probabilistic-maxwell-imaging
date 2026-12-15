"""Off-line simulator. Run before opening any of the scored estimates. No code design."""
import numpy as np, scipy.linalg as la
import hardware as h,design as d,model,fine,json,sys,gc
from pathlib import Path
OFF=d.DATA/'offline'
def geo(name):
    return d.array_geo() if name=='S1' else json.loads((d.DATA/'geometry.json').read_text())[name]
def profiles(arm,mult,seed=2026121307):
    g=geo(arm)
    # independent normal / tangential / vertical mounting errors, face-dependent in-plane rotation
    r=np.random.default_rng(seed)
    errors=r.uniform(-1,1,(4,12))
    for j,ids in enumerate([d.active,d.hidden]):
        for key,pert in zip((('r','u','z','tilt'),('b','br','bz','bt'))[j],errors):
            c=1. if key in ('bt','tilt') else .0003/(299792458./3.e9)
            g[key]=(np.array(g[key])+pert[list(ids)]*mult*c).tolist()
    return g
def condition(arm,env):
    g=geo(arm);level='main'
    if env=='fine':level='fine'
    elif env=='coarse':level='coarse'
    elif env.startswith('tol'):g=profiles(arm,float(env[3:])/100.)
    return g,level
def truth(cohort):
    if cohort=='old':
        a=np.load(d.ROOT/'kernel/data/parents.npz')
        return a['fine'],a['objects']
    if cohort=='new':
        a=np.load(OFF/'blind.npz')
        return a['x'],a['ids']
    if cohort=='confirm':
        a=np.load(OFF/'confirm.npz');return a['x'],a['ids']
    if cohort=='dev':return np.array([d.ball(16).reshape([16]*3)]),['ball']
def file(arm,env,cohort,f):
    return OFF/'waves'/f'{arm}_{env}_{cohort}_{round(1000*f)}.npz'
def fields(box,X,optimized=False):
    # Only nonzero dielectric columns are required. Cache the exact reaction in metal space.
    n=X.shape[-1];p,h0=d.grid(n)
    active=np.flatnonzero(X.reshape(len(X),-1).max(0)>0)
    coord=p[active];M=len(box.z)
    fc=np.empty((len(active),3,M),complex)
    rc=np.empty_like(fc)
    for k in range(0,len(active),144):
        sl=slice(k,k+144)
        block=d.rwg.field(box.m,box.k,coord[sl]).reshape(-1,M)*h0**1.5
        response=la.lu_solve(box.lu,block.T,check_finite=False)
        response-=box.j@(box.b.T@response)
        fc[sl]=block.reshape(-1,3,M);rc[sl]=response.T.reshape(-1,3,M)
    az=[];res=[];sy=[];kk=box.k
    if optimized:
        stride=np.array([(2*n-1)**2,2*n-1,1])
        positions=np.indices((n,n,n)).reshape(3,-1).T[active]@stride
        delta=(np.indices((2*n-1,)*3).reshape(3,-1).T-n+1)*h0
        origin=(n-1)*stride.sum()
        kernel=d.dyad(delta,kk)*h0**3
    for x in X.reshape(len(X),-1)[:,active]:
        idx=np.flatnonzero(x)
        pp=coord[idx]
        a=kk*h0*(3/(4*np.pi))**(1/3)
        m=3*len(idx);G=np.empty((m,m),complex)
        F=fc[idx].reshape(m,M);R=rc[idx].reshape(m,M)
        E=F@box.j
        for i in range(0,len(idx),120):
            sl=slice(i,min(i+120,len(idx)));s=slice(3*sl.start,3*sl.stop)
            if optimized:
                t=kernel[origin+positions[idx[sl],None]-positions[idx][None,:]]
            else:t=d.dyad(pp[sl,None]-pp[None,:],kk)*h0**3
            t[np.arange(sl.stop-i),np.arange(i,sl.stop)]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(kk*h0)**3/(6*np.pi))
            G[s]=t.transpose(0,2,1,3).reshape(-1,m)+box.q*(F[s]@R.T)
        del F,R,t
        if optimized:
            xx=np.repeat(x[idx],3)
            T=np.empty_like(G,order='F')
            np.multiply(G,-xx[None,:],out=T)
            T.flat[::len(T)+1]+=1
            lu,piv,e,info=la.lapack.zgesv(T,E,overwrite_a=True)
            if info:raise ArithmeticError(info)
            del T,lu
            z=box.zp-box.q*E.T@(xx[:,None]*e)
        else:z,e=d.material((box.zp,E,G,box.q),x[idx])
        res.append(la.norm(e-E-G@(np.repeat(x[idx],3)[:,None]*e))/la.norm(E))
        sy.append(d.rel(z,z.T));az.append(z);del G
    return np.asarray(az),np.array(res),np.array(sy)
def simulate(arm,env,cohorts,tones=(*h.FS,h.TEST)):
    g,level=condition(arm,env)
    for f in tones:
        box=None
        for key in cohorts:
            dest=file(arm,env,key,f)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():continue
            st=d.clock()
            if box is None:box=d.Box(g,f,level)
            X,ids=truth(key)
            z,r,s=fields(box,X,env in ("fine","coarse","tol50") or key=="confirm")
            info=d.runtime(st)
            assert np.max(r)<1e-9 and np.max(s)<1e-9
            tmp=dest.with_suffix(f'.{d.os.getpid()}.tmp.npz')
            np.savez_compressed(tmp,z=z,blank=box.zp,id=ids,err=r,recip=s,n=X.shape[-1],dof=len(box.z),geom=json.dumps(g),**info)
            tmp.replace(dest)
            print(dest.name,info,flush=True)
            gc.collect()
        del box
if __name__=='__main__':simulate(sys.argv[1],sys.argv[2],sys.argv[3:])

