"""Galerkin PEC EFIE for triangular sheets; exp(+j omega t), G=exp(-j k R)/(4 pi R).

A coefficient in A is the *total* flux across its interior edge.
On its first triangle f=(r-r_free)/(2 A); on the second the sign flips.
No half edges. Geometry and k use one common unit of length.
"""
import ctypes as ct
import functools
import os
import pathlib
import subprocess
import sys
import numpy as np

ETA = 376.730313668

class Mesh:
    """Flat triangles sharing vertex indices. No zero-area or multiway edges."""
    def __init__(self,vertices,faces):
        self.vertices=v=np.ascontiguousarray(vertices,dtype=np.float64)
        self.faces=t=np.ascontiguousarray(faces,dtype=np.int32)
        if v.ndim!=2 or t.ndim!=2 or v.shape[1]!=3 or t.shape[1]!=3:
            raise ValueError('expected vertices (N,3), faces (T,3)')
        if t.min()<0 or t.max()>=len(v) or not np.isfinite(v).all():
            raise ValueError('invalid vertex or face')
        nodes=v[t]
        self.centers=nodes.mean(1)
        cross=np.cross(nodes[:,1]-nodes[:,0],nodes[:,2]-nodes[:,0])
        self.areas=np.linalg.norm(cross,axis=1)/2
        if not (self.areas>0).all(): raise ValueError('zero area face')
        self.normals=cross/(2*self.areas[:,None])
        adjacency={}
        for f,face in enumerate(t):
            for a in range(3):
                e=tuple(sorted((int(face[(a+1)%3]),int(face[(a+2)%3]))))
                adjacency.setdefault(e,[]).append((f,a))
        if any(len(q)>2 for q in adjacency.values()): raise ValueError('non-manifold edge')
        keep=[e for e,q in adjacency.items() if len(q)==2]
        if not keep: raise ValueError('no interior edges')
        self.edges=np.array(keep,np.int32)
        incidence=np.array([adjacency[e] for e in keep],np.int32)
        self.plus,self.minus=incidence[:,:,0].T
        a,b=incidence[:,:,1].T
        self.free=np.column_stack((t[self.plus,a],t[self.minus,b]))
        # sign * (global RWG index + 1) per opposite local vertex. 0 on boundary.
        self.dof=np.zeros_like(t)
        self.dof[self.plus,a]=np.arange(1,len(keep)+1)
        self.dof[self.minus,b]=-np.arange(1,len(keep)+1)

def mass(mesh):
    """Exact integral of f_m dot f_n on all triangles, dense."""
    p=mesh.vertices[mesh.faces]-mesh.centers[:,None,:]
    gram=p@p.transpose(0,2,1)
    # E[(r-r_centroid)^2] = sum_i ||v_i - r_centroid||^2 / 12
    block=(gram+np.trace(gram,axis1=1,axis2=2)[:,None,None]/12)/(4*mesh.areas[:,None,None])
    m=np.zeros((len(mesh.edges),len(mesh.edges)))
    for i in range(3):
        for j in range(3):
            u,v=mesh.dof[:,i],mesh.dof[:,j]
            ok=(u!=0)&(v!=0)
            np.add.at(m,(abs(u[ok])-1,abs(v[ok])-1),np.sign(u[ok])*np.sign(v[ok])*block[ok,i,j])
    return m

def current(mesh,coeff):
    """Surface-current density at every centroid, one coefficient vector."""
    c=np.asarray(coeff)
    if c.shape!=(len(mesh.edges),): raise ValueError('expected a single M-vector')
    local=np.r_[0,c][np.abs(mesh.dof)]*np.sign(mesh.dof)
    return np.einsum('ti,tic->tc',local,mesh.centers[:,None,:]-mesh.vertices[mesh.faces])/(2*mesh.areas[:,None])

@functools.lru_cache(None)
def _lib():
    src=pathlib.Path(__file__).with_name('rwg_kernel.cpp')
    dest=src.parent/'__pycache__'/('rwg_kernel'+('.dylib' if sys.platform=='darwin' else '.so'))
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists() or dest.stat().st_mtime_ns<src.stat().st_mtime_ns:
        scratch=dest.with_name(dest.name+'.'+str(os.getpid()))
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC',
                        '-dynamiclib' if sys.platform=='darwin' else '-shared',
                        str(src),'-o',str(scratch)],check=True)
        os.replace(scratch,dest)
    lib=ct.CDLL(str(dest))
    i,d,p=ct.c_int,ct.c_double,ct.c_void_p
    lib.assemble.restype=lib.evaluate.restype=None
    lib.assemble.argtypes=[i,i,p,p,p,d,d,i,p,p,i,p]
    lib.evaluate.argtypes=[i,i,p,p,p,d,d,i,p,i,p]
    return lib

def _base(mesh,k,eta):
    if not np.isfinite(k) or not np.isfinite(eta) or k<=0 or eta<=0:
        raise ValueError('real positive k and eta required')
    return (len(mesh.faces),len(mesh.edges),mesh.vertices.ctypes.data,mesh.faces.ctypes.data,
            mesh.dof.ctypes.data,float(k),float(eta))

def impedance(mesh,k,eta=ETA,*,order=6,high=False):
    """Return unsymmetrized M x M impedance. Order sets Duffy Gauss rule.
    high=True uses a higher-order nonsingular product rule."""
    out=np.zeros((len(mesh.edges),len(mesh.edges)),np.complex128)
    nodes,weights=np.polynomial.legendre.leggauss(order)
    x,w=(nodes+1)/2,weights/2
    _lib().assemble(*_base(mesh,k,eta),order,x.ctypes.data,w.ctypes.data,int(high),out.ctypes.data)
    return out

def _evaluate(mesh,k,points,eta,mode):
    q=np.ascontiguousarray(points,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=3: raise ValueError('expected points or directions (N,3)')
    out=np.zeros((len(q),3,len(mesh.edges)),np.complex128)
    _lib().evaluate(*_base(mesh,k,eta),len(q),q.ctypes.data,mode,out.ctypes.data)
    return out

def field(mesh,k,points,eta=ETA):
    """E radiated per basis coefficient at off-surface observations, (N,3,M)."""
    return _evaluate(mesh,k,points,eta,0)

def plane(mesh,k,directions):
    """Integral of f exp(-j k d dot r) for each direction, (N,3,M)."""
    return _evaluate(mesh,k,directions,ETA,1)
