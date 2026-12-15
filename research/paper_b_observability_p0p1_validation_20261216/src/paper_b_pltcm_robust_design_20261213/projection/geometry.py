"""Differentiated Galerkin reciprocity, repeated across the four frequencies."""
from scope import *
import ctypes as ct, subprocess, functools
from copy import deepcopy

MOUNT=.0003/(299792458./3e9)
KIND=(('r','u','z','tilt'),('b','br','bz','bt'))
DELTA=1e-4
@functools.lru_cache
def lib():
    src=HERE/'strip.cpp'
    dest=SCR/('strip'+('.dylib' if sys.platform=='darwin' else '.so'))
    if not dest.exists() or max(src.stat().st_mtime_ns, (SCR/'rwg_kernel.cpp').stat().st_mtime_ns)>dest.stat().st_mtime_ns:
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC','-I',str(SCR),
                       '-dynamiclib' if sys.platform=='darwin' else '-shared',str(src),'-o',str(dest)],check=True)
    L=ct.CDLL(str(dest));i,dbl,p=ct.c_int,ct.c_double,ct.c_void_p
    L.mutual.restype=None
    L.mutual.argtypes=[i,i,p,p,p,dbl,dbl,i,i,i,p,p]
    return L
def perturb(g,direction):
    out=deepcopy(g)
    for a,ids in enumerate((d.active,d.hidden)):
        for i,key in enumerate(KIND[a]):
            out[key]=(np.array(g[key])+direction[list(ids),i]*(MOUNT if i<3 else 1.)).tolist()
    return out
def init(box):
    m=box.m
    pts,step=d.grid(8); pts=np.ascontiguousarray(pts)
    F=d.rwg.field(m,box.k,pts).reshape(len(pts)*3,-1)*step**1.5
    R=la.lu_solve(box.lu,F.T)
    R-=box.j@(box.b.T@R)
    e=F@box.j
    G=d.green(8,box.k)+box.q*(F@R)
    return (box.zp,e,G,box.q),R
def one_strip(box,idx):
    m=box.m
    k=box.k; nedge=len(m.edges)
    nt=(len(m.faces)-box.wall)//12
    pts,step=d.grid(8); pts=np.ascontiguousarray(pts)
    s=box.wall+idx*nt; t=s+nt
    dof=m.dof[s:t]
    indices=np.unique(np.abs(dof[dof!=0]))-1
    j=int(indices.min());w=len(indices)
    assert np.all(indices==np.arange(w)+j)
    faces=m.faces[s:t];ids=np.unique(faces)
    local=np.ascontiguousarray((np.abs(dof)-j)*np.sign(dof),dtype=np.int32)
    point,vec,wid=d.stations(box.g)
    center=point[idx];main=vec[idx];trans=wid[idx]
    u=(m.vertices[ids]-center)@main;v=(m.vertices[ids]-center)@trans
    def sample(direction):
        p,x,y=d.stations(perturb(box.g,direction))
        vertices=m.vertices.copy()
        vertices[ids]=p[idx]+u[:,None]*x[idx]+v[:,None]*y[idx]
        z=np.zeros((w,nedge),complex)
        lib().mutual(len(m.faces),nedge,vertices.ctypes.data,m.faces.ctypes.data,m.dof.ctypes.data,
                     k,d.ETA,s,t,j,m.vertices.ctypes.data,z.ctypes.data)
        out=np.zeros((len(pts)*3,w),complex)
        rwg._lib().evaluate(nt,w,vertices.ctypes.data,faces.ctypes.data,local.ctypes.data,k,d.ETA,
                        len(pts),pts.ctypes.data,0,out.ctypes.data)
        return z,out*step**1.5
    for l in range(4):
        move=np.zeros((12,4));move[idx,l]=DELTA
        za,fa=sample(move)
        zb,fb=sample(-move)
        yield j,(za-zb)/(2*DELTA),(fa-fb)/(2*DELTA)
def make(arm,f):
    loc=prefix(arm,f)
    if (loc/'assembly_v2.json').exists(): return
    loc.mkdir(exist_ok=True,parents=True)
    st=d.clock()
    box=d.Box(geom(arm),f)
    a,R=init(box)
    p=model.path(arm,f)
    p.parent.mkdir(parents=True,exist_ok=True)
    np.savez(p,z=a[0],e=a[1],G=a[2],q=box.q,g=json.dumps(box.g))
    np.save(loc/'R.npy',R)
    np.save(loc/'curr.npy',box.j)
    info=d.runtime(st)
    offsets=[]; t0=d.clock()
    for k in range(12):
        for l,(ix,z,F) in enumerate(one_strip(box,k)):
            if k==l==0:
                Z=np.lib.format.open_memmap(loc/'Z.npy','w+',np.complex128,(48,*z.shape))
                fields=np.lib.format.open_memmap(loc/'F.npy','w+',np.complex128,(48,*F.shape))
            offsets.append(ix)
            Z[4*k+l]=z
            fields[4*k+l]=F
    del Z,fields
    np.save(loc/'offsets.npy',offsets)
    cost={'arm':arm,'f':f,'build':info,'mutual':d.runtime(t0),'total':d.runtime(st),
          'recip':d.rel(box.z,box.z.T),'dof':len(box.z),'G_recip':d.rel(a[2],a[2].T)}
    d.dump(loc/'assembly_v2.json',cost)
    print('ready',cost,flush=True)
def scatter(arm,f,a,x):
    loc=prefix(arm,f)
    zp,ec,_=inv.wave(a,x)
    pol=a[-1]*np.repeat(x,3)[:,None]*ec
    j0=np.load(loc/'curr.npy')
    jx=j0+np.load(loc/'R.npy',mmap_mode='r')@pol
    cat=np.hstack((j0,jx))
    Z=np.load(loc/'Z.npy',mmap_mode='r')
    fields=np.load(loc/'F.npy',mmap_mode='r')
    offsets=np.load(loc/'offsets.npy')
    y=np.empty((2,48,12,12),complex)
    for t,j in enumerate(offsets):
        s=slice(j,j+Z.shape[1])
        vol=fields[t].T@pol
        L=Z[t]@cat
        y[0,t]=j0[s].T@L[:,:12]
        y[1,t]=jx[s].T@(L[:,12:]-vol)
    return zp,ec,y+y.transpose(0,1,3,2)
if __name__=='__main__':
    for arm in ARMS:
        for f in h.FS:
            make(arm,f)
