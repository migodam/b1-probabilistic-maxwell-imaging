"""Body-fitted full-vector Maxwell half-space transfer with uniform cubic current modes."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")
import argparse
import gc
import itertools
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import ngsolve as ng
from netgen.occ import Box, Glue, OCCGeometry, Pnt
from pec_vie import green_at, circuit_impedance, compute_waves
from forward_gate import pilot_geometry

HERE = Path(__file__).resolve().parent

def box(lo, hi):
    return Box(Pnt(*map(float, lo)), Pnt(*map(float, hi)))

def mesh_fixture(array, target_box, h, h_target, h_ports, half_width, top, pad, embedded=()):
    x = [-half_width-pad, -half_width, half_width, half_width+pad]
    y = x
    z = [0, top, top+pad]
    parts = []
    core = []
    holes = []
    cuts = [("target", *target_box, h_target)]
    cuts.extend((f"feed{i}", c-w/2, c+w/2, h_ports) for i, (c,w) in enumerate(zip(array.centers,array.widths)))
    for name, lo, hi, size in cuts:
        if any(np.asarray(lo) < [-half_width,-half_width,0]) or any(np.asarray(hi)>[half_width,half_width,top]):
            raise ValueError("source or target outside unstretched region")
        solid = box(lo,hi)
        solid.mat(name)
        solid.maxh = size
        holes.append(solid)
        if name=='target' and embedded:
            pieces=[solid]
            for surface in embedded:
                updated=[]
                for piece in pieces:
                    intersection=piece*surface
                    if len(intersection.solids) and intersection.mass>1e-13 and piece.mass-intersection.mass>1e-13:
                        updated.extend((piece-surface).solids)
                        updated.extend(intersection.solids)
                    else:
                        updated.append(piece)
                pieces=updated
            for piece in pieces:
                piece.mat(name)
                piece.maxh=h_target
            core.extend(pieces)
        else:
            core.append(solid)
    for i,j,k in itertools.product(range(3),range(3),range(2)):
        cell = box([x[i],y[j],z[k]],[x[i+1],y[j+1],z[k+1]])
        is_inner = (i,j,k)==(1,1,0)
        if is_inner:
            for solid in holes:
                cell = cell - solid
        cell.mat("air" if is_inner else "pml")
        for face in cell.faces:
            c = face.center
            if abs(c.z) < 1e-7: face.name="ground"
            elif min(abs(abs(c.x)-x[-1]), abs(abs(c.y)-y[-1]), abs(c.z-z[-1]))<1e-7: face.name="trunc"
        parts.append(cell)
    geo=OCCGeometry(Glue(parts+core))
    mesh=ng.Mesh(geo.GenerateMesh(maxh=h, grading=.34))
    mesh.SetPML(ng.pml.Cartesian((-half_width,-half_width,0),(half_width,half_width,top),alpha=mesh_fixture.alpha*1j),"pml")
    return mesh
mesh_fixture.alpha = 1.4

def tensor_cf(values):
    if isinstance(values, ng.CoefficientFunction) and values.dims==(3,3): return values
    a=np.asarray(values, dtype=object)
    if a.shape == (): return ng.Id(3)*values
    if a.shape != (3,3): raise ValueError("contrast must be scalar or 3x3")
    return ng.CoefficientFunction(tuple(complex(x) if np.isscalar(x) else x for x in a.flat), dims=(3,3))

def draw_solution(mesh, fes, rhs, eps_background, frequency, contrast, inverse="umfpack"):
    w=2*np.pi*frequency
    u,v=fes.TnT()
    a=ng.BilinearForm(fes,symmetric=False)
    a += ((ng.curl(u)*ng.curl(v))-w*w*eps_background*(u*v))*ng.dx
    if contrast is not None:
        chi=tensor_cf(contrast(ng.x,ng.y,ng.z,frequency))
        a += -w*w*((chi*u)*v)*ng.dx("target",bonus_intorder=4)
    tick=perf_counter()
    a.Assemble()
    assembled=perf_counter()
    inv=a.mat.Inverse(fes.FreeDofs(),inverse=inverse)
    factored=perf_counter()
    resp=np.empty((len(rhs),len(rhs)),complex)
    res=[]
    inside=np.array(fes.FreeDofs(),dtype=bool)
    for p, load in enumerate(rhs):
        vec=load.vec.CreateVector()
        vec.data=inv * load.vec
        check=load.vec.CreateVector()
        check.data=a.mat*vec-load.vec
        res.append(np.linalg.norm(check.FV().NumPy()[inside])/(np.linalg.norm(load.vec.FV().NumPy()[inside]) or 1.))
        for q,test in enumerate(rhs):
            resp[q,p]=np.dot(test.vec.FV().NumPy(),vec.FV().NumPy())
    return resp, dict(assembly_seconds=assembled-tick,factor_seconds=factored-assembled,apply_seconds=perf_counter()-factored,
                      max_linear_residual=float(max(res)),rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30)

def solve(array,target_box,contrast,frequency=1.,eps_background=1+.01j,h=.30,h_target=.08,h_ports=.07,
          order=0,half_width=.65,top=.94,pad=.44,alpha=1.4,threads=2,inverse="umfpack",
          tuning=None,mesh=None):
    ng.SetNumThreads(threads)
    mesh_fixture.alpha=alpha
    started=perf_counter()
    if mesh is None: mesh=mesh_fixture(array,target_box,h,h_target,h_ports,half_width,top,pad)
    fes=ng.HCurl(mesh,order=order,complex=True,dirichlet="ground|trunc")
    print(dict(mesh_elements=mesh.ne,space_ndof=fes.ndof,mesh_seconds=perf_counter()-started),flush=True)
    rhs=[]
    volumes=[]
    for p,(ww,axes) in enumerate(zip(array.widths,array.axes)):
        vol=ng.Integrate(1,mesh,definedon=mesh.Materials(f"feed{p}"))
        volumes.append(vol)
        if abs(vol/ww**3-1)>1e-6: raise ValueError("source volume mismatch")
        for direction in axes:
            load=ng.LinearForm(fes)
            source=ng.CoefficientFunction(tuple(map(float,direction)))
            load += (1/ww**3)*(source*fes.TestFunction())*ng.dx(f"feed{p}")
            load.Assemble()
            rhs.append(load)
    empty,empty_cost=draw_solution(mesh,fes,rhs,eps_background,frequency,None,inverse)
    gc.collect()
    loaded,loaded_cost=draw_solution(mesh,fes,rhs,eps_background,frequency,contrast,inverse)
    k=2*np.pi*frequency
    dz=-1j*k*(loaded-empty)
    green=green_at(frequency,eps_background)
    z0,tune=circuit_impedance(green,array,17,tuning=tuning,frequency=frequency)
    local=np.diag(array.loss+1j*np.where(tune>=0,tune/frequency,tune*frequency))
    empty_fem=local-1j*k*empty
    ref_mut=local-z0
    rr=lambda a,b:float(np.linalg.norm(a-b)/(np.linalg.norm(b) or 1.))
    passivity=lambda z:float(np.linalg.eigvalsh((z+z.T.conj())/2).min())
    metrics=dict(empty=empty_cost,target=loaded_cost,ndof=fes.ndof,tetrahedra=mesh.ne,secs=perf_counter()-started,
                 NGsolve=ng.__version__,order=order,h=h,h_target=h_target,h_ports=h_ports,
                 half_width=half_width,top=top,pad=pad,pml_alpha_im=alpha,frequency=frequency,threads=threads,
                 materials=list(mesh.GetMaterials()),boundaries=list(set(mesh.GetBoundaries())),feed_vol=volumes,
                 bare_empty_transimpedance_relative=rr(1j*k*empty,ref_mut),
                 empty_series_impedance_relative=rr(empty_fem,z0),
                 delta_reciprocity=rr(dz.T,dz),min_h_z0=passivity(z0),min_h_z=passivity(z0+dz),
                 min_h_fem_z0=passivity(empty_fem),min_h_fem_z=passivity(empty_fem+dz))
    return dict(dz=dz,z=z0,z_empty_fem=empty_fem,raw_empty=empty,raw_target=loaded,
                full=compute_waves(z0,dz,array.reference),array_centers=array.centers,axes=array.axes,ports_width=array.widths),metrics,mesh

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name,val in [('h',.30),('h_target',.08),('h_ports',.07),('half_width',.65),('top',.94),('pad',.44),('alpha',1.4)]:
        p.add_argument('--'+name,type=float,default=val)
    p.add_argument("--order",type=int,default=0)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inverse",default="umfpack")
    args=vars(p.parse_args())
    out=args.pop("out")
    arr=pilot_geometry(.12)
    center=np.array([0,0,.28])
    chi=green_at(1.,1+.01j).materials()['strong']
    data,metrics,mesh=solve(arr,(center-.12,center+.12),lambda x,y,z,f:chi,**args)
    for path in sorted((HERE.parent/"pilot").glob("mesh_n*.npz")):
        z=np.load(path)
        w=compute_waves(z['z'],z['dz'],1)
        d=data['full']-w
        pairs=np.triu_indices(4)
        metrics[path.stem]=dict(dz_relative=float(np.linalg.norm(data['dz']-z['dz'])/np.linalg.norm(z['dz'])),
               wave_rms_sigma=float(np.sqrt(np.mean(abs(d[pairs])**2))/.0002))
    np.savez_compressed(out.with_suffix('.npz'),**data)
    out.with_suffix('.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics),flush=True)
