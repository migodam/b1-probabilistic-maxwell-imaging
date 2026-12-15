"""Exact restriction to nonzero dielectric columns, from P6-v2 boundary.py."""
import design as d
from design import np,la,grid,dyad,rwg
import hardware as h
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
def one(box,x):
    keep=np.flatnonzero(x)
    m=restrict(box,x.shape[0],keep)
    z,E=d.material(m,x.ravel()[keep])
    residual=la.norm(E-m[1]-m[2]@(np.repeat(x.ravel()[keep],3)[:,None]*E))/la.norm(m[1])
    return z,residual
def prep(name,g,level='main'):
    for f in h.FS:
        p=d.DATA/'calibration'/f'{name}_{level}_{round(f*1000)}.npz'
        if p.exists():continue
        p.parent.mkdir(exist_ok=True)
        start=d.clock()
        box=d.Box(g,f,level)
        zb,r=one(box,d.ball(16).reshape((16,)*3))
        print(name,f,r,d.runtime(start),flush=True)
        np.savez(p,z=box.zp,zb=zb,err=r,**d.runtime(start))
        del box
if __name__=='__main__':
    import json,sys
    g=json.loads((d.DATA/'geometry.json').read_text()) if (d.DATA/'geometry.json').exists() else {'S1':d.array_geo()}
    for name in sys.argv[1:]:prep(name,g[name])
