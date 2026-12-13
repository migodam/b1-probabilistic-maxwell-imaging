"""Small reciprocal RWG/sampled vector volume solver. exp(+jwt); distances in lambda."""
from pathlib import Path
from itertools import product
import json, time, resource, sys, csv
import numpy as np
import scipy.linalg as la
import rwg

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'
SCR=ROOT.parents[1]/'.artifacts'/ROOT.name
K=2*np.pi
ETA=rwg.ETA
Q=1j*K/ETA
DIMS=np.array([.76,.66,.56])
RS=.15
U=np.triu_indices(4)
CODES=np.load(OUT/'codes.npy').astype(int)
SIG=.0002
BASE=dict(closed=True,r=.238,pol=0,shift=0.)
ACTIVE=(1,4,7,10)
AUX=np.eye(12,4)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
def rel(x,y):return float(la.norm(x-y)/max(la.norm(y),1e-24))
def rms(x):return float(np.sqrt(np.mean(abs(x)**2)))
def db(x):return float(20*np.log10(max(x,1e-20)))
def real(x):return np.concatenate((x.real,x.imag),axis=0)
def dump(path,info):
    def plain(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(info,indent=2,ensure_ascii=False,default=plain,allow_nan=False)+'\n')
def table(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def grid(n):
    h=.24/n
    return (np.indices((n,n,n)).reshape(3,-1).T-(n-1)/2)*h,h
def stations(g):
    pts=[];vec=[];wd=[]
    for f,(axis,sgn) in enumerate([(0,1),(1,1),(0,-1),(1,-1)]):
        direction=1-axis if (g['pol']>>f)&1 else 2
        side=3-axis-direction
        for j in range(3):
            c=sgn*g['r']*np.eye(3)[axis]+(j-1)*.118*np.eye(3)[side]
            c+=g['shift']*((f+j)%3-1)*np.eye(3)[direction]
            pts.append(c);vec.append(np.eye(3)[direction]);wd.append(np.eye(3)[side])
    return np.array(pts),np.array(vec),np.array(wd)
def structure(g,nw=6,ns=10,kind='array',width=1):
    assert ns%2==0
    vertices=[];ids={};faces=[];ports=[]
    def node(x):
        key=tuple(np.round(x,12))
        if key not in ids:
            ids[key]=len(vertices);vertices.append(x)
        return ids[key]
    def panel(c,u,v,n,m):
        a=[[node(c+u*(i/n-.5)+v*(j/m-.5)) for j in range(m+1)] for i in range(n+1)]
        for i,j in product(range(n),range(m)):
            l,b,t,h=a[i][j],a[i+1][j],a[i][j+1],a[i+1][j+1]
            faces.extend([[l,b,h],[l,h,t]] if (i+j)%2==0 else [[l,b,t],[b,h,t]])
        return a[n//2]
    if g['closed'] and kind!='single':
        for axis,sgn in product(range(3),[-1,1]):
            c=np.eye(3)[axis]*sgn*DIMS[axis]/2
            u,v=np.diag(DIMS)[[(axis+1)%3,(axis+2)%3]]
            panel(c,u,v*sgn,nw,nw)
    wall=len(faces)
    if kind!='wall':
        for c,v,w in zip(*stations(g)):
            ports.append((panel(c,.30*v,.024*w,ns,width),v))
            if kind=='single': break
    m=rwg.Mesh(vertices,faces)
    feed=np.zeros((len(m.edges),len(ports)))
    edge_map={tuple(e):i for i,e in enumerate(m.edges)}
    for t,(pts,v) in enumerate(ports):
        for l,r in zip(pts,pts[1:]):
            a=edge_map[tuple(sorted((l,r)))]
            feed[a,t]=np.sign((m.centers[m.minus[a]]-m.centers[m.plus[a]])@v)
    assert np.all(np.sum(abs(feed),axis=0)==width)
    return m,feed,wall

def dyad(d,k=K):
    """(k^2 I + grad grad) exp(-jkr)/(4 pi r) excluding self."""
    r=la.norm(d,axis=-1)
    r=np.where(r==0,1.,r)
    u=d/r[...,None]
    t=k*r
    return ((np.exp(-1j*t)/(4*np.pi*r**3))[...,None,None]*
       ((t*t-1-1j*t)[...,None,None]*np.eye(3)+(3+3j*t-t*t)[...,None,None]*u[...,None]*u[...,None,:]))
def green(n):
    p,h=grid(n)
    a=K*h*(3/(4*np.pi))**(1/3)
    g=dyad(p[:,None]-p[None,:])*h**3
    # equal-volume sphere real self and exact point radiation reaction
    g[np.arange(n**3),np.arange(n**3)]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(K*h)**3/(6*np.pi))
    return g.transpose(0,2,1,3).reshape(3*n**3,-1)

def isolated(ns=10,width=1):
    m,b,_=structure(BASE,ns=ns,kind='single',width=width)
    z=rwg.impedance(m,K)+RS*rwg.mass(m)
    j=la.solve(z,b[:,0]);j0=b[:,0]@j
    moment=(m.areas[:,None]*rwg.current(m,j/j0)).sum(0)
    return 1/j0,moment[2]

class Chamber:
    def __init__(self,g,nw=6,ns=10,width=1):
        start=time.perf_counter()
        self.g=g
        self.m,self.b,self.wall=structure(g,nw,ns,width=width)
        self.z=rwg.impedance(self.m,K)+RS*rwg.mass(self.m)
        self.sym=rel(self.z.T,self.z)
        self.lu=la.lu_factor(self.z)
        self.w=la.lu_solve(self.lu,self.b)
        self.zp=la.inv(self.b.T@self.w)
        self.j=self.w@self.zp
        self.cost=time.perf_counter()-start
    def fields(self,n,full=False):
        p,h=grid(n)
        f=rwg.field(self.m,K,p).reshape(len(p)*3,-1)*h**1.5
        self.f=f
        em=f@self.j
        if not full:return self.zp,em
        r=la.lu_solve(self.lu,f.T)
        g=green(n)+Q*(f@(r-self.j@(self.b.T@r)))
        return self.zp,em,g
def point(g,n,ns,width=1,cal=None):
    """One Hertzian moment per port with measured isolated input impedance."""
    zs,moment=isolated(ns,width)
    c,d,_=stations(g)
    p,h=grid(n)
    e=np.einsum('ijuv,jv->iuj',dyad(p[:,None]-c[None,:]),d)*moment/Q*h**1.5
    z=-np.einsum('iu,ijuv,jv->ij',d,dyad(c[:,None]-c[None,:]),d)*moment**2/Q
    np.fill_diagonal(z,zs)
    return z if cal is None else cal,e.reshape(-1,12),green(n)

def perm(active):
    return np.array(list(active)+[i for i in range(12) if i not in active])
def loads(off,tune):
    z=np.full((len(CODES),12),50+1j*tune,complex)
    z[:,4:]=3+1j*(60*(CODES-1)+off+tune)
    return z
def network(z,active,tune,off):
    idx=perm(active)
    z=z[np.ix_(idx,idx)]
    zz=z[None,:,:]+loads(off,tune)[:,:,None]*np.eye(12)
    ii=2*np.sqrt(50.)*np.linalg.inv(zz)[:,:,:4]
    s=np.eye(4)-np.sqrt(50.)*ii[:,:4,:]
    return s,ii[:,np.argsort(idx),:]
def all_s(z,tune):
    return np.eye(12)-100*la.inv(z+(50+1j*tune)*np.eye(12))
def echo(z,active,tune,off):
    i=perm(active)
    b=all_s(z,tune)[np.ix_(i[:4],i[4:])]
    l=loads(off,0)[:,4:]
    return db(rms((b[None]*((l-50)/(l+50))[:,None])@b.T))
def material(z,e,g,x):
    xx=np.repeat(x,3)
    ec=la.solve(np.eye(len(xx))-g*xx[None],e,check_finite=False)
    return z-Q*e.T@(xx[:,None]*ec),ec
def hfields(ec,ii):
    return (ec[None]@ii).reshape(len(ii),-1,3,4)
def jac(h):
    a,b=U
    return (-Q/2*np.einsum('kqca,kqcb->kabq',h,h,optimize=True)[:,a,b]).reshape(len(h)*10,-1)
def predict(model,x,active,tune,off,deriv=False):
    z,ec=material(*model,x)
    s,i=network(z,active,tune,off)
    return (s,jac(hfields(ec,i))) if deriv else s
def spectrum(j):
    return la.svdvals(real(j),check_finite=False)*(.1*np.sqrt(j.shape[1])/SIG)
def metrics(s):
    return dict(rank=int(np.sum(s>=1)),phi=float(np.log1p(s*s).sum()),s1=float(s[0]),frob=float(la.norm(s)),
                rank_lo=int(np.sum(s>=2)),rank_hi=int(np.sum(s>=.5)),pr=float((s@s)**2/(s**2@s**2)))
