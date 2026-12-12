"""Independent metallic and dielectric sweeps at the frozen ports and materials."""
from experiment import *
import csv
OUT=DATA/'boundary'
FREQUENCIES=(2.7,3.,3.15,3.5,3.6)
def sample(m,X):
    z,e,G,q=m
    d=[]
    for x in X:
        active=np.flatnonzero(x)
        ii=(active[:,None]*3+np.arange(3)).ravel()
        # Exact removal of columns multiplied by zero. No amplitude cutoff.
        t=(z,e[ii],G[np.ix_(ii,ii)],q)
        d.append(material(t,x[active])[0]-z)
    return np.array(d)
def restrict(box,n,keep):
    p,h=grid(n)
    p=p[keep]
    k=box.k
    a=k*h*(3/(4*np.pi))**(1/3)
    G=dyad(p[:,None]-p[None,:],k)*h**3
    G[np.arange(len(p)),np.arange(len(p))]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(k*h)**3/(6*np.pi))
    G=G.transpose(0,2,1,3).reshape(3*len(p),-1)
    f=rwg.field(box.m,k,p).reshape(3*len(p),-1)*h**1.5
    r=la.lu_solve(box.lu,f.T)
    e=f@box.j
    r-=box.j@(box.b.T@r)
    G+=box.q*(f@r)
    return box.zp,e,G,box.q
def path_at(v,f,level,n):return OUT/f'{v}_{f}_{level}_{n}.npz'
def prepare(v,f,level,ns):
    box=None
    for n in ns:
        p=path_at(v,f,level,n)
        if p.is_file():continue
        t=clock()
        X=inputs(n).reshape(6,-1)
        if n==6:X=np.vstack((X,ball(6)))
        if level=='main' and n<=8:
            m=get(v,f,level,n)
            dim=1968
        else:
            if box is None:box=Box(designs()[v],f,level)
            dim=len(box.z)
            cells=np.flatnonzero(np.max(abs(X),axis=0))
            X=X[:,cells]
            m=restrict(box,n,cells)
        dz=sample(m,X)
        Z=m[0]
        np.savez_compressed(p,Z=Z,dz=dz)
        rec=dict(view=v,f=f,level=level,n=n,dim=dim,used=X.shape[1],sym=rel(Z,Z.T),
                 err=rel(dz,dz.transpose(0,2,1)),**runtime(t))
        print(v,f,level,n,rec['dim'],round(rec['sec'],1),round(rec['MiB'],1),flush=True)
        dump(p.with_suffix('.json'),rec)
        del m
def take(v,f,level,n):
    with np.load(path_at(v,f,level,n)) as p:
        return p['Z'],p['dz']
def wave(cfg,f,Z,D):
    def response(z):
        t=matched(z,f)[0]
        if f==oob:return t[W],unobs(t)
        return measure(z,loads(cfg,f)),unobs(t)
    w,h=response(Z)
    data=[response(Z+d) for d in D[:6]]
    return np.stack([a-w for a,b in data]),np.stack([b-h for a,b in data]),w
def all_readouts():
    tt=clock()
    cfg=read('E')
    detail=[];summary=[];echoes=[];stats=[]
    def compare(arm,f,v,kind,left,right):
        c=cfg[arm]
        a,b=take(v,f,*left);u,d=take(v,f,*right)
        ref,href,w0=wave(c,f,u,d)
        test,h,w=wave(c,f,a,b)
        cor,hc,wc=wave(c,f,u,b)
        t=dict(arm=arm,f=f,view=v,sweep=kind,from_mesh='%s_%d'%left,to_mesh='%s_%d'%right)
        rows=[]
        for i in range(6):
            row=dict(Z=rel(a,u),blank=rel(w,w0),dZ=rel(b[i],d[i]),A=rel(test[i],ref[i]),calA=rel(cor[i],ref[i]),
                     H=rel(h[i],href[i]),calH=rel(hc[i],href[i]),A_abs=rms(test[i]-ref[i]),H_abs=rms(h[i]-href[i]))
            rows.append(row)
            detail.append(dict(**t,id=i+1,**row))
        summary.append(dict(**t,**{k:np.median([r[k] for r in rows]) for k in rows[0]}))
    for arm in ['baseline','mobile']:
        c=cfg[arm]
        for f in FREQUENCIES:
            v=view(c,f)
            if f!=oob:
                for level in ['coarse','main','fine']:
                    z,d=take(v,f,level,6)
                    z0=take(v,f,'main',6)[0]
                    l=loads(c,f)
                    p,q=echo(z,z+d[-1],l,f);r,s=echo(z0,z0+d[-1],l,f)
                    echoes.append(dict(arm=arm,f=f,level=level,first=p,ball=q,first_cal=r,ball_cal=s))
                val=wave(c,f,*take(v,f,'main',6))
                old=np.load(ident('E',arm,6)/'offline.npz')
                i=c['fs'].index(f)
                np.testing.assert_allclose(val[0]+val[2],old['target'][:,i],rtol=1e-10,atol=1e-11)
            for k,j in [('coarse','main'),('fine','main'),('coarse','fine')]:compare(arm,f,v,'metal',(k,6),(j,6))
            for k,j in [(5,6),(6,8),(8,10),(10,12),(5,12),(6,12),(8,12)]:
                compare(arm,f,v,'volume',('main',k),('main',j))
    for p in sorted(OUT.glob('*.json')):stats.append(json.loads(p.read_text()))
    table(DATA/'boundary_detail.csv',detail);table(DATA/'boundary_median.csv',summary)
    table(DATA/'boundary_cost.csv',stats);table(DATA/'boundary_echo.csv',echoes)
    print('postprocess',runtime(tt))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=sorted(set((view(c,f),f) for k,c in read('E').items() if k in ('baseline','mobile') for f in FREQUENCIES))
    for level,ns in [('coarse',[6]),('main',[5,6,8,10,12]),('fine',[6])]:
        for v,f in plan:prepare(v,f,level,ns)
    all_readouts()
if __name__=='__main__':main()
