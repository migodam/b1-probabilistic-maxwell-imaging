"""Scattered H(curl) field with independently integrated finite volume current illuminations."""
import argparse
import gc
import json
import hashlib
import os
import resource
from pathlib import Path
from time import perf_counter
import ngsolve as ng
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator
from pec_vie import green_at, circuit_impedance
from blind_models import (make_array, select_array, apply_load, upper_indices, CENTER, WIDTH,
                         EPS_BACKGROUND, frequency_for, SIGMA, passivity, shunt_states, rf_terms)
from mac_memory_slot import reserve_mac_memory_slot
from phantoms import make_object, profile
from dev_reference import smooth_profile
from fem_reference import mesh_fixture,tensor_cf

HERE=Path(__file__).resolve().parent

def independent_drive(points,array,frequency,eps_bg,quad=5):
    """Direct volume quadrature of outgoing dyadic from finite cubic sources and PEC image."""
    x,w=leggauss(quad)
    nodes=np.stack(np.meshgrid(x,x,x,indexing='ij'),axis=-1).reshape(-1,3)
    weights=np.einsum('i,j,k->ijk',w,w,w).ravel()/8
    k0=2*np.pi*frequency
    k=k0*np.sqrt(eps_bg)
    drive=np.empty((len(points),array.nport,3),complex)
    pol=array.axes.shape[1]
    for site,(center,width,axes) in enumerate(zip(array.centers,array.widths,array.axes)):
        for m in range(0,len(points),192):
            pts=points[m:m+192]
            sums=np.zeros((len(pts),pol,3),complex)
            for sign in (False, True):
                positions=(center+width*nodes/2)*([1,1,-1] if sign else 1)
                modes=axes*([-1,-1,1] if sign else 1)
                delta=pts[:,None,:]-positions
                rad=np.linalg.norm(delta,axis=-1)
                direction=delta/rad[:,:,None]
                near=(1j*k/rad-1/rad**2)/k**2
                common=1j*k0*np.exp(1j*k*rad)/(4*np.pi*rad)
                isotropic=(common*(1+near))@weights
                longitudinal=-(common*(1+3*near))*weights
                contracted=direction@modes.T
                sums+=isotropic[:,None,None]*modes[None,:,:]+np.einsum('pq,pqa,pqj->paj',longitudinal,contracted,direction)
            drive[m:m+192,site*pol:(site+1)*pol,:]=sums
    return drive

def surface_drive(points,array,f,order):
    from aperture_surface import surface_average
    g=green_at(f,EPS_BACKGROUND)
    fields=[]
    for center,sz,axis in zip(array.centers,array.widths,array.axes):
        b=surface_average(points-center,sz,g,order)
        b+=surface_average(points-center*np.array([1,1,-1]),sz,g,order)*np.array([-1,-1,1])
        fields.append((b@axis.T).transpose(0,2,1))
    return np.concatenate(fields,axis=1)

def second_diff(values,axis):
    ordered=np.moveaxis(values,axis,0)
    ans=np.empty_like(ordered)
    ans[1:-1]=ordered[2:]-2*ordered[1:-1]+ordered[:-2]
    ans[0]=2*ordered[0]-5*ordered[1]+4*ordered[2]-ordered[3]
    ans[-1]=2*ordered[-1]-5*ordered[-2]+4*ordered[-3]-ordered[-4]
    return np.moveaxis(ans,0,axis)

def grid_drive(array,f,lower,upper,cheb,vox,quad,surface_order=0,quadratic=False):
    mono=-np.cos(np.pi*np.arange(cheb)/(cheb-1))
    xyz=np.stack(np.meshgrid(*[lo+(mono+1)*(hi-lo)/2 for lo,hi in zip(lower,upper)],indexing='ij'),axis=-1).reshape(-1,3)
    samples=(surface_drive(xyz,array,f,surface_order) if surface_order else independent_drive(xyz,array,f,EPS_BACKGROUND,quad)).reshape(cheb,cheb,cheb,-1)
    transform=BarycentricInterpolator(mono,np.eye(cheb))(np.linspace(-1,1,vox))
    interp=samples
    for axis in range(3):
        interp=np.moveaxis(np.tensordot(transform,interp,axes=(1,axis)),0,axis)
    out=[]
    fractions=[(v-lo)*(vox-1)/(hi-lo) for v,lo,hi in zip((ng.x,ng.y,ng.z),lower,upper)]
    fractions=[v-ng.floor(v) for v in fractions]
    curvatures=[t*(1-t)*.5 for t in fractions]
    def coeff(grid):
        return ng.VoxelCoefficient(tuple(lower),tuple(upper),np.ascontiguousarray(grid.T))
    for p in range(array.nport):
        entries=[]
        for j in range(3):
            values=interp[:,:,:,p*3+j]
            entry=coeff(values)
            if quadratic:
                for axis,weight in enumerate(curvatures):
                    entry-=weight*coeff(second_diff(values,axis))
            entries.append(entry)
        out.append(ng.CF(tuple(entries)))
    return out,interp

def independent_born(interp,lower,upper,numeric_contrast,f):
    from scipy.integrate import simpson
    n=interp.shape[0]
    coords=[np.linspace(lo,hi,n) for lo,hi in zip(lower,upper)]
    weights=[simpson(np.eye(n),x=c,axis=0) for c in coords]
    result=0
    for i,x in enumerate(coords[0]):
        points=np.stack(np.meshgrid([x],coords[1],coords[2],indexing="ij"),axis=-1).reshape(-1,3)
        chi=np.asarray(numeric_contrast(points,f))
        b=np.ascontiguousarray(interp[i].reshape(n*n,-1,3)).transpose(0,2,1)
        wt=(weights[0][i]*np.outer(weights[1],weights[2])).ravel()
        if chi.ndim==0:
            out=chi*b
        elif chi.shape==(len(points),):
            out=chi[:,None,None]*b
        else:
            out=chi@b
        result+=np.einsum("v,vip,viq->pq",wt,b,out,optimize=True)
    return result

def solve_scattered(array,chi_fn,center,width,f,opts,*,numeric_contrast=None,ellipsoids=None):
    """Use callable tensor CF; optional independent Born cubature requires its NumPy counterpart."""
    if opts.volume_born and numeric_contrast is None:
        raise ValueError('independent Born integration requires a matching continuous material evaluator')
    if (opts.fit_shoulders or opts.enrich_radius) and ellipsoids is None:
        raise ValueError('interior fitted or enriched mesh needs declared ellipsoid geometry')
    ng.SetNumThreads(opts.threads)
    lower,upper=center-width/2,center+width/2
    mesh_fixture.alpha=opts.alpha
    from dataclasses import replace
    empty_array=replace(array,centers=array.centers[:0],widths=array.widths[:0],axes=array.axes[:0])
    start=perf_counter()
    extra=[]
    if opts.fit_shoulders:
        extra=[np.asarray(ellipsoids[k]).tolist() for k in ('centers','rotations','radii')]
        # Preserve the already archived development mesh and checksum.
        exposed=make_object(0,'dev')
        if all(np.array_equal(ellipsoids[k],exposed[k]) for k in ('centers','rotations','radii')):
            extra=['smooth_shoulders_dev0_v1']
    geo_key=json.dumps([list(lower),list(upper),opts.h,opts.h_target,opts.half_width,opts.top,opts.pad,ng.__version__]+extra)
    cache=HERE/"meshes"
    cache.mkdir(exist_ok=True)
    mesh_path=cache/(hashlib.sha256(geo_key.encode()).hexdigest()[:16]+".vol.gz")
    if mesh_path.exists():
        mesh=ng.Mesh(str(mesh_path))
        mesh.SetPML(ng.pml.Cartesian((-opts.half_width,-opts.half_width,0),(opts.half_width,opts.half_width,opts.top),alpha=opts.alpha*1j),"pml")
    else:
        embedded=[]
        if opts.fit_shoulders:
            if opts.legacy: raise ValueError('smooth-shoulder mesh applies only to smooth dev0')
            from netgen.occ import Axes, Pnt, Dir, Ellipsoid
            obj=ellipsoids
            for c,R,r in zip(obj['centers'],obj['rotations'],obj['radii']):
                axes=Axes(Pnt(*c), Dir(*R[:,2]),Dir(*R[:,0]))
                for scale in (1.,np.sqrt(1-.57)):
                    embedded.append(Ellipsoid(axes,*(r*scale)))
        mesh=mesh_fixture(empty_array,(lower,upper),opts.h,opts.h_target,opts.h_ports,opts.half_width,opts.top,opts.pad,embedded)
        temp=mesh_path.with_name(str(os.getpid())+".vol.gz")
        mesh.ngmesh.Save(str(temp))
        temp.replace(mesh_path)
    fes=ng.HCurl(mesh,order=opts.order,complex=True,dirichlet='ground|trunc',order_policy=ng.ORDER_POLICY.VARIABLE)
    if opts.target_order:
        material=ellipsoids if opts.enrich_radius else None
        for e in mesh.Elements(ng.VOL):
            if e.mat != 'target':
                continue
            local_order=opts.target_order
            if opts.enrich_radius:
                center_e=np.mean([tuple(mesh[v].point) for v in e.vertices],axis=0)
                distances=[np.linalg.norm((center_e-c)@R/r) for c,R,r in zip(material['centers'], material['rotations'], material['radii'])]
                if min(distances)>opts.enrich_radius:
                    local_order=opts.order
                if opts.shell_order and any(opts.shell_lo<=r<=opts.shell_hi for r in distances):
                    local_order=max(local_order,opts.shell_order)
            for edge in e.edges:
                if fes.GetOrder(edge)<local_order: fes.SetOrder(edge,local_order)
            for face in e.faces:
                if fes.GetOrder(face)<local_order: fes.SetOrder(face,local_order)
            fes.SetOrder(ng.NodeId(ng.CELL,e.nr),local_order)
        fes.UpdateDofTables()
    print(dict(tets=mesh.ne,ndof=fes.ndof),flush=True)
    chi=tensor_cf(chi_fn(ng.x,ng.y,ng.z,f))
    u,v=fes.TnT()
    w=2*np.pi*f
    bddc=None
    def assemble(condense,attach=False):
        nonlocal bddc
        op=ng.BilinearForm(fes,symmetric=opts.symmetric,condense=condense)
        op+=((ng.curl(u)*ng.curl(v))-w*w*EPS_BACKGROUND*(u*v))*ng.dx
        op+=-w*w*((chi*u)*v)*ng.dx('target',bonus_intorder=opts.bonus)
        if opts.bddc and attach:
            bddc=ng.Preconditioner(op,'bddc',inverse=opts.inverse)
        op.Assemble()
        return op
    a=assemble(opts.condense,attach=True)
    t=perf_counter()
    analytic,grid=grid_drive(array,f,lower,upper,opts.cheb,opts.vox,opts.quad,opts.surface_order,opts.quadratic_interp)
    rng=np.random.default_rng(7821)
    tests=rng.uniform(lower,upper,(61,3))
    samples=np.array([[b(mesh(*p)) for b in analytic] for p in tests])
    direct=independent_drive(tests,array,f,EPS_BACKGROUND,opts.quad+3)
    irr=np.linalg.norm(samples-direct)/np.linalg.norm(direct)
    wt=np.asarray([chi(mesh(*point)) for point in tests]).reshape(-1,3,3)
    wt_norm=np.linalg.norm(wt@direct.transpose(0,2,1))
    rel_wt=float(np.linalg.norm(wt@(samples-direct).transpose(0,2,1))/wt_norm) if wt_norm else None
    print(dict(drive_seconds=perf_counter()-t,illumination_error=irr),flush=True)
    roi=mesh.Materials('target')
    rhs=[]
    born=np.empty((array.nport,array.nport),complex)
    if opts.volume_born:
        born[:]=independent_born(grid,lower,upper,numeric_contrast,f)
    del grid
    exact=ng.InnerProduct
    def bil(x,y):
        return x*y
    for p,b in enumerate(analytic):
        cb=(chi*b).Compile()
        l=ng.LinearForm(fes)
        l+=exact(cb,v)*ng.dx('target',bonus_intorder=opts.bonus)
        l.Assemble()
        assembled_load=l.vec.CreateVector()
        assembled_load.data=l.vec
        rhs.append(assembled_load)
        for q in range(0 if opts.volume_born else p+1):
            born[q,p]=born[p,q]=ng.Integrate(bil(cb,analytic[q]).Compile(),mesh,definedon=roi,order=2*opts.order+opts.bonus)
    del analytic,cb,b,l,assembled_load
    gc.collect()
    tf=perf_counter()
    if opts.bddc:
        from ngsolve.krylovspace import GMRESSolver
        inv=GMRESSolver(a.mat,pre=bddc.mat,tol=3e-11,maxiter=260,restart=70,printrates=False)
    else:
        inv=a.mat.Inverse(fes.FreeDofs(coupling=opts.condense),inverse=opts.inverse)
    factor=perf_counter()-tf
    tt=perf_counter()
    correction=np.zeros_like(born)
    free=np.array(fes.FreeDofs(),bool)
    residual=[]
    iterations=[]
    residual_operator=assemble(False) if opts.condense else a
    for p,load in enumerate(rhs):
        sol=load.CreateVector()
        if opts.condense:
            reduced=load.CreateVector()
            reduced.data=load+a.harmonic_extension_trans*load
            sol.data=inv*reduced
            sol.data+=a.harmonic_extension*sol
            sol.data+=a.inner_solve*load
        else:
            sol.data=inv*load
        resid=load.CreateVector(); resid.data=residual_operator.mat*sol-load
        load_norm=np.linalg.norm(load.FV().NumPy()[free])
        residual.append(np.linalg.norm(resid.FV().NumPy()[free])/(load_norm or 1.))
        if opts.bddc:
            iterations.append(inv.iterations)
            print('krylov',p,inv.iterations,residual[-1],flush=True)
        for q,l in enumerate(rhs):
            correction[q,p]=np.dot(l.FV().NumPy(),sol.FV().NumPy())*w**2
        checkpoint=opts.out.with_suffix('.partial.npz')
        temp=checkpoint.with_name(checkpoint.stem+'.tmp.npz')
        np.savez_compressed(temp,solved=np.arange(p+1),born=born,correction=correction[:,:p+1],residual=np.array(residual),array_centers=array.centers,axes=array.axes,ports_width=array.widths,frequency=f,mesh_file=mesh_path.name)
        temp.replace(checkpoint)
    dz=1j*w*(born+correction)
    stats=dict(mesh_file=mesh_path.name,mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),krylov_iterations=iterations,ndof=fes.ndof,tets=mesh.ne,mesh_illumination_error=float(irr),material_weighted_illumination_error=rel_wt,seconds=perf_counter()-start,
               max_residual=float(max(residual)),factor_seconds=factor,solve_seconds=perf_counter()-tt,
               rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30,reciprocity=np.linalg.norm(dz-dz.T)/(np.linalg.norm(dz) or 1.))
    return dz,born,correction,stats

def options_parser():
    arg=argparse.ArgumentParser()
    for name,value in [('threads',2),('order',1),('cheb',14),('vox',51),('quad',5),('bonus',5)]:
        arg.add_argument('--'+name,type=int,default=value)
    for name,value in [('h',.24),('h_target',.04),('h_ports',.04),('half_width',.60),('top',.85),('pad',.44),('alpha',1.4),('gap',.04)]:
        arg.add_argument('--'+name,type=float,default=value)
    arg.add_argument('--legacy',action='store_true')
    arg.add_argument('--volume_born',action='store_true')
    arg.add_argument('--condense',action='store_true')
    arg.add_argument('--bddc',action='store_true')
    arg.add_argument('--inverse',default='umfpack')
    arg.add_argument('--symmetric',action='store_true')
    arg.add_argument('--also_h1',action='store_true')
    arg.add_argument('--fit_shoulders',action='store_true')
    arg.add_argument('--enrich_radius',type=float,default=0.)
    arg.add_argument('--surface_order',type=int,default=0)
    arg.add_argument('--quadratic_interp',action='store_true')
    arg.add_argument('--fixed_tuner',action='store_true')
    arg.add_argument('--target_order',type=int,default=0)
    arg.add_argument('--shell_order',type=int,default=0)
    arg.add_argument('--shell_lo',type=float,default=.61)
    arg.add_argument('--shell_hi',type=float,default=1.03)
    arg.add_argument('--block',default='T100')
    arg.add_argument('--out',type=Path,required=True)
    return arg

def reference_options(out,**overrides):
    """Create discretization and cost settings for the callable, offline acquisition interface."""
    opts=options_parser().parse_args(['--out',str(out)])
    unknown=set(overrides)-set(vars(opts))
    if unknown: raise TypeError(f'unknown reference settings: {sorted(unknown)}')
    for key,value in overrides.items(): setattr(opts,key,value)
    return opts

def main():
    opts=options_parser().parse_args()
    reserve_mac_memory_slot("三维 NGSolve 边元")
    f=frequency_for(opts.block)
    if opts.legacy:
        from forward_gate import pilot_geometry
        array=pilot_geometry(.12); center=np.array([0.,0.,.28]); width=.24
        chi=lambda x,y,z,f:green_at(f,EPS_BACKGROUND).materials()['strong']
        numeric_contrast=lambda points,f:chi(None,None,None,f)
        material=None
    else:
        array=select_array(make_array(opts.gap),opts.block)
        center=CENTER; width=WIDTH; material=make_object(0,'dev'); chi=smooth_profile(material)
        numeric_contrast=lambda points,f:(1+.012j/f)*profile(points,material)
    all_array=array
    if opts.also_h1:
        if opts.legacy or opts.block!='T100': raise ValueError('H1 reuse requires T100 geometry at the same frequency')
        all_array=make_array(opts.gap)
    ng.SetNumThreads(opts.threads)
    with ng.TaskManager():
        dz,born,corr,stats=solve_scattered(all_array,chi,center,width,f,opts,numeric_contrast=numeric_contrast,ellipsoids=material)
    if opts.also_h1:
        held=select_array(all_array,'H1')
        sl=slice(array.nport,None)
        zh,_=circuit_impedance(green_at(f,EPS_BACKGROUND),held,17)
        held_values=dict(dz=dz[sl,sl],z=zh,born=born[sl,sl],correction=corr[sl,sl],array_centers=held.centers,axes=held.axes,ports_width=held.widths,frequency=f)
        for arm in ('full','drop_cross','drop_feedback'):
            held_values[arm]=apply_load(zh,held_values['dz'],held,'H1',arm)[0]
        np.savez_compressed(opts.out.with_name(opts.out.stem+'_H1.npz'),**held_values)
        dz,born,corr=(x[:array.nport,:array.nport] for x in (dz,born,corr))
    green=green_at(f,EPS_BACKGROUND)
    ref=green_at(1.,EPS_BACKGROUND)
    tuning=circuit_impedance(ref,array,17)[1] if opts.fixed_tuner else None
    z0,tune_used=circuit_impedance(green,array,17,tuning=tuning,frequency=f)
    vals=dict(z=z0,dz=dz,born=born,correction=corr,array_centers=array.centers,axes=array.axes,ports_width=array.widths,frequency=f,local_loss=array.loss,reference_resistance=array.reference,tuner=tune_used)
    if opts.legacy:
        from pec_vie import compute_waves
        vals['full']=compute_waves(z0,dz,array.reference)
        for p in sorted((HERE.parent/'pilot').glob('mesh_n*.npz')):
            d=np.load(p); v=compute_waves(d['z'],d['dz'],array.reference)
            dr=(vals['full']-v)[np.triu_indices(array.nport)]
            stats[p.stem]=dict(dz_rel=float(np.linalg.norm(dz-d['dz'])/np.linalg.norm(d['dz'])),wave_rms_sigma=float(np.sqrt(np.mean(abs(dr)**2))/SIGMA))
    else:
        vals['shunt_states']=np.stack(shunt_states(array,opts.block))
        vals['rf_direct'],vals['rf_tracking'],vals['rf_match']=rf_terms(array,opts.block)
        for arm in ('full','drop_feedback','drop_cross'):
            vals[arm]=apply_load(z0,dz,array,opts.block,arm)[0]
        stats['physical_passivity']=passivity(z0+dz,vals['full'])
        for group in (None,'co','cross'):
            j,k=upper_indices(array,opts.block,group=group)
            stats[f'deletion_sigma_{group or "all"}']=float(np.sqrt(np.mean(abs((vals['full']-vals['drop_feedback'])[:,j,k])**2))/SIGMA)
    stats.update({k:v for k,v in vars(opts).items() if k!='out'})
    np.savez_compressed(opts.out.with_suffix('.npz'),**vals)
    opts.out.with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats),flush=True)

if __name__=='__main__': main()
