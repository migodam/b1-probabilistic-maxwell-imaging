"""Assemble only off-diagonal pairs of disjoint rigid RWG components.

Intra-component Galerkin integrals are invariant under rigid motions. Compare
against original unsymmetrized assembly in check.py before interpreting results.
"""
from common_b import *
import ctypes as ct,subprocess
rwg=d.rwg
@lru_cache(None)
def crosslib():
    source=(P/'kernel/rwg_kernel.cpp').read_text()
    orig='for(auto &a:t) for(auto &b:t){'
    assert source.count(orig)==1
    source=source.replace('int hi,C *Z){','int hi,C *Z,int wall,int block){').replace(orig,
       '''for(int ii=0;ii<nt;ii++) for(int jj=ii<wall?wall:wall+((ii-wall)/block+1)*block;jj<nt;jj++){
           auto &a=t[ii];auto &b=t[jj];''')
    ext='.dylib' if sys.platform=='darwin' else '.so'
    lib=SCR/('disjoint'+ext)
    if not lib.is_file():
        tmp=lib.with_suffix(f'.{os.getpid()}'+ext)
        subprocess.run([os.getenv('CXX','c++'),'-O3','-std=c++17','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',
            '-x','c++','-','-o',str(tmp)],input=source,text=True,check=True)
        tmp.replace(lib)
    dll=ct.CDLL(str(lib))
    dll.assemble.argtypes=rwg._lib().assemble.argtypes+[ct.c_int,ct.c_int]
    dll.assemble.restype=None
    return dll
def exact(m,k):return rwg.impedance(m,k)+d.RS*rwg.mass(m)
@lru_cache(4)
def diagonal(f,level,roof):
    path=SCR/f'static_{f}_{level}_{roof}.npz'
    if path.is_file():
        with np.load(path) as a:return a['wall'],a['strip']
    g=d.array_geo();g['roof']=roof
    nw,ns,width=d.levels[level]
    k=f*2*np.pi/3
    A,B=[exact(d.structure(g,nw,ns,kind,width)[0],k) for kind in ('wall','single')]
    t=path.with_suffix(f'.{os.getpid()}.npz')
    np.savez(t,wall=A,strip=B);t.replace(path)
    return A,B
class FastBox(d.Box):
    def __init__(self,g,f,level='main'):
        self.g=g;self.k=2*np.pi*f/3;self.q=1j*self.k/d.ETA
        assert d.clearance(g)>.0001
        nw,ns,width=d.levels[level]
        self.m,self.b,self.wall=d.structure(g,nw,ns,width=width)
        m=self.m;N=len(m.edges)
        n,w=np.polynomial.legendre.leggauss(6)
        x=(n+1)/2;w=w/2
        z=np.zeros((N,N),complex)
        crosslib().assemble(*rwg._base(m,self.k,d.ETA),6,x.ctypes.data,w.ctypes.data,0,z.ctypes.data,self.wall,2*ns*width)
        W,T=diagonal(f,level,g.get('roof') or 0)
        assert len(W)+12*len(T)==N
        z+=z.T;z[:len(W),:len(W)]=W
        for i in range(len(W),N,len(T)):z[i:i+len(T),i:i+len(T)]=T
        self.z=z;self.lu=la.lu_factor(z)
        j=la.lu_solve(self.lu,self.b)
        self.zp=la.inv(self.b.T@j)
        self.j=j@self.zp
def fastmodel(name,f,g,n=8,level='main',box=None):
    path=model.path(name,f,n,level)
    if path.is_file():return model.model(name,f,n,level,g)
    if box is None:box=FastBox(g,f,level)
    z,e,G=box.fields(n,True)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{os.getpid()}.npz')
    np.savez(tmp,z=z,e=e,G=G,q=box.q,g=json.dumps(g));tmp.replace(path)
    return z,e,G,box.q

if __name__=='__main__':
    rows=[]
    for name,f in [('R003',3.5),('S2',3.0)]:
        t=d.clock();g=gs()[name];b=FastBox(g,f);a=(*b.fields(8,True),b.q)
        tm=d.runtime(t)
        t=d.clock()
        orig=d.Box(g,f);exact_a=(*orig.fields(8,True),orig.q)
        plan=basecfg(f)
        raw=block(a,f,plan,d.ball(8))[0];ref=block(exact_a,f,plan,d.ball(8))[0]
        row=dict(id=name,f=f,Z=d.rel(b.z,orig.z),z=d.rel(a[0],exact_a[0]),e=d.rel(a[1],exact_a[1]),G=d.rel(a[2],exact_a[2]),A=d.rel(raw,ref),fast_s=tm['sec'],fast_cpu=tm['cpu'],**d.runtime(t))
        print(row,flush=True)
        assert max(row[k] for k in ('Z','z','e','G','A'))<1e-8
        rows.append(row);del b,orig
    d.table(OUT/'assembly.csv',rows)
