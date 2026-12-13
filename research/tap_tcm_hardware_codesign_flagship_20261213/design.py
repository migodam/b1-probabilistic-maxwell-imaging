"""P6-v2. Physical coordinates in lambda at 3 GHz. Positive time convention."""
from pathlib import Path
import json,math,sys,time,os
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'kernel'))
from engine import ETA, CODES, DIMS, RS, grid, dyad, rwg, table, dump, rss, rms, rel, real, db
from inversion import prior, geometry, resample
from itertools import product
DATA=ROOT/'data'
SCR=Path(os.environ.get('P6_SCR',ROOT.parents[1]/'.artifacts'/ROOT.name))
freqs=(2.7,3.,3.3)
oob=3.6
active=(1,4,7,10)
hidden=tuple(i for i in range(12) if i not in active)
I=np.eye(12)
PA=I[:,active]
PB=I[:,hidden]
T0=180.5392732820049
SIG=.0002
U=np.triu_indices(4)
V=np.triu_indices(8)
levels={'coarse':(6,10,1),'main':(8,14,2),'fine':(10,18,3),'mid':(10,18,2)}
def arr(x,n=4):
    return np.broadcast_to(np.asarray(x,float),(n,))
def array_geo(r=.238,tilt=0.,z=0.,u=0.,b=.238,bz=0.,bt=0.,br=.118):
    return {k:arr(x,n).tolist() for k,x,n in [('r',r,4),('tilt',tilt,4),('z',z,4),('u',u,4),('b',b,8),('bz',bz,8),('bt',bt,8),('br',br,8)]}
def stations(g):
    pts=[];vec=[];wd=[]
    for f,(axis,sgn) in enumerate([(0,1),(1,1),(0,-1),(1,-1)]):
        t,h=np.eye(3)[[1-axis,2]]
        for j in range(3):
            i=2*f+int(j==2)
            if j==1:r,u,z,al=[g[key][f] for key in ('r','u','z','tilt')]
            else:
                r,u,z,al=[g[key][i] for key in ('b','br','bz','bt')]
                u*=(j-1)
            th=np.deg2rad(al)
            pts.append(sgn*r*np.eye(3)[axis]+u*t+z*h)
            vec.append(np.cos(th)*h+np.sin(th)*t)
            wd.append(np.cos(th)*t-np.sin(th)*h)
    return np.array(pts),np.array(vec),np.array(wd)
def clearance(g):
    # Guard by non-overlap of axis-aligned bounding boxes for these finite strips.
    c,v,w=stations(g);h=.15*abs(v)+.012*abs(w)
    delta=np.max(abs(c[:,None]-c[None,:])-h[:,None]-h[None,:],axis=-1)
    return min((.5*DIMS-abs(c)-h).min(),(delta+I).min(),(abs(c)-h-.12).max(axis=1).min())

def structure(g,nw=6,ns=10,kind='array',width=1):
    assert ns%2==0
    vertices=[];ids={};faces=[];ports=[]
    def node(x):
        if g.get('roof',0) and abs(x[2]-DIMS[2]*.5)<1e-10:
            x=x.copy()
            x[2]+=g['roof']*(1-max(abs(2*x[0]/DIMS[0]),abs(2*x[1]/DIMS[1])))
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
    if kind!='single':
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


def green(n,k):
    p,h=grid(n)
    a=k*h*(3/(4*np.pi))**(1/3)
    g=dyad(p[:,None]-p[None,:],k)*h**3
    g[np.arange(n**3),np.arange(n**3)]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(k*h)**3/(6*np.pi))
    return g.transpose(0,2,1,3).reshape(3*n**3,-1)
class Box:
    def __init__(self,g,f,level='main'):
        self.g=g;self.k=2*np.pi*f/3;self.q=1j*self.k/ETA
        assert clearance(g)>.0001
        w,s,t=levels[level]
        self.m,self.b,self.wall=structure(g,nw=w,ns=s,width=t)
        self.z=rwg.impedance(self.m,self.k)+RS*rwg.mass(self.m)
        self.lu=la.lu_factor(self.z)
        v=la.lu_solve(self.lu,self.b)
        self.zp=la.inv(self.b.T@v)
        self.j=v@self.zp
    def fields(self,n,full=False):
        p,h=grid(n)
        self.f=f=rwg.field(self.m,self.k,p).reshape(len(p)*3,-1)*h**1.5
        e=f@self.j
        if not full:return self.zp,e
        r=la.lu_solve(self.lu,f.T)
        G=green(n,self.k)+self.q*(f@(r-self.j@(self.b.T@r)))
        return self.zp,e,G
def rest(f):return 50+1j*T0*f/3
def baseline():
    return dict(name='original',g=array_geo(),circuit={str(f):[0.]*4+[0.,60.] for f in freqs})
def impedance(x,f,codes=CODES):
    x=np.asarray(x)
    l=np.full((len(codes),12),rest(f),complex)
    if x.size==240:
        l[:,hidden]=3+1j*rest(f).imag
        return l+1j*x.reshape(20,12)
    l[:,active]+=1j*x[:4]
    l[:,hidden]=3+1j*(T0*f/3+x[4]+x[5]*(codes-1))
    if len(x)>=14:l[:,hidden]+=1j*x[6:14]
    return l
def loads(cfg,f):
    return impedance(cfg['circuit'][str(float(f))],f)
def drive(z,l):
    i=2*np.sqrt(50)*np.linalg.inv(z[None]+l[:,:,None]*I[None])[:,:,active]
    return np.eye(4)-np.sqrt(50)*i[:,active,:],i
def matched(z,f):
    i=2*np.sqrt(50)*la.inv(z+rest(f)*I)
    return I-np.sqrt(50)*i,i
def first(z,l,f):
    if np.max(abs(l[:,active]-l[0,active]))>1.e-12:
        r=l.copy();r[:,hidden]=rest(f)
        b=-100*np.linalg.inv(z[None]+r[:,:,None]*I[None])[:,active,:][:,:,hidden]
        v=l[:,hidden]-1j*rest(f).imag
        return (b*((v-50)/(v+50))[:,None])@b.transpose(0,2,1)
    r=l[0].copy()
    r[list(hidden)]=rest(f)
    b=-100*la.inv(z+np.diag(r))[np.ix_(active,hidden)]
    v=l[:,hidden]-1j*rest(f).imag
    return (b[None]*((v-50)/(v+50))[:,None])@b.T
def upper(s):
    return s[:,U[0],U[1]].ravel()
def unobs(s):
    return s[np.ix_(hidden,hidden)][V]
def measure(z,l):
    return upper(drive(z,l)[0])
def ball(n):
    p,h=grid(n);a=np.linspace(-3,3,7)*h/7
    return 1.5*sum((la.norm(p+off,axis=1)<=.075).astype(float) for off in product(a,repeat=3))/343
def material(model,x):
    z,e,g,q=model
    xx=np.repeat(x,3)
    a=-g*xx[None];a.flat[::len(a)+1]+=1
    E=la.solve(a,e,overwrite_a=True,check_finite=False)
    return z-q*e.T@(xx[:,None]*E),E
def jac(e,i,q):
    h=(e[None]@i).reshape(len(i),-1,3,i.shape[-1])
    p,t=np.triu_indices(i.shape[-1])
    return (-q/2*np.einsum('krca,krcb->kabr',h,h,optimize=True)[:,p,t]).reshape(-1,h.shape[1])
def deriv(z,e,q,l,f):
    s,i=drive(z,l)
    sh,ih=matched(z,f)
    return upper(s),jac(e,i,q),unobs(sh),jac(e,ih[None,:,hidden],q)
def echo(z,zb,l,f):
    return np.array([db(rms(first(z,l,f))),db(rms(measure(zb,l)-measure(z,l)))])
def pack_cfg(name,g,X):
    return dict(name=name,g=g,circuit={str(f):np.asarray(x).tolist() for f,x in zip(freqs,X)})
def sims(g,f,level,ns,full=True):
    box=Box(g,f,level)
    for n in ns:
        yield (*box.fields(n,full),box.q)
def clock():
    return time.perf_counter(),time.process_time()
def runtime(t):
    return dict(sec=time.perf_counter()-t[0],cpu=time.process_time()-t[1],MiB=rss())

