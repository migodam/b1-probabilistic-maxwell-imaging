"""First-order shell physics, exact film counterexamples, and one exposed 3-D mother.

The only target packet read is the named 2026-12-08 completed study's exposed
ifrank26_vec_blind_03_loaded_w3. No input/output belonging to the new confirmatory
cohort is opened. The geometry is recovered from the old public generator.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import svd, svdvals

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "maxwell_interface_rank_20261208"
sys.path.insert(0, str(PREVIOUS))
from trace_maxwell import Surface, Transmission, radial, star_modes, star_surface, trace_grid
from vector_data import EXTRA, K, OUT, POSITIONS, SIGMA, control_geometry, polar_modes, port_map


def pack(wave):
    ix = np.triu_indices(wave.shape[0])
    z = wave[ix]
    return np.concatenate((z.real,z.imag),axis=0)*np.sqrt(2)/SIGMA


def rms(wave):
    return float(np.sqrt(np.mean(abs(wave)**2)))


def complement(nuisance, columns):
    if not nuisance.size:
        return columns, 0
    left,singular,_ = svd(nuisance,full_matrices=False,check_finite=False)
    rank = int(np.sum(singular > singular[0]*1e-10))
    q = left[:,:rank]
    return columns - q@(q.T@columns),rank


def condition(matrix, physical_proxy):
    """Nuisance acts jointly on all admitted blocks, in physically scaled coordinates."""
    target = matrix[:,:3]
    nuisance = matrix[:,3:]
    restricted,rank = complement(nuisance,target)
    s = svdvals(restricted)
    t,_ = complement(np.column_stack((nuisance,target[:,1:])),target[:,0])
    thin,_ = complement(np.column_stack((nuisance,physical_proxy[:,1:])),physical_proxy[:,0])
    full_angle = float(abs(np.vdot(t,thin)) / (np.linalg.norm(t)*np.linalg.norm(thin)))
    return dict(nuisance_rank=rank, real_rows=len(matrix), singular=s.tolist(),
                smallest_conditional_Fisher=float(s[-1]**2), log_thick_efficient_amplitude=float(np.linalg.norm(t)),
                material_profiled_sigma=svdvals(complement(nuisance,target[:,1:])[0]).tolist(),
                normal_template_eff_norm=float(np.linalg.norm(thin)), normal_vs_finite_alignment=full_angle)


def exact_film(epsilon, thickness, angle, polarization):
    c = np.cos(angle)
    q = np.sqrt(epsilon-np.sin(angle)**2+0j)
    ya,yb=(c,q) if polarization=="TE" else (1/c,epsilon/q)
    rho=(ya-yb)/(ya+yb)
    w=np.expm1(2j*K*q*thickness)
    return -rho*w/(1-rho*rho*(1+w))


def film_witness():
    eps=7.+.2j
    other=1+(eps-1)/2
    angle=np.pi/3
    c,s=np.cos(angle),np.sin(angle)
    rows=[]
    for h in (.0128,.0064,.0032,.0016,.0008,.0004,.0002):
        wave={p:exact_film(eps,h,angle,p) for p in ("TE","TM")}
        twin={p:exact_film(other,2*h,angle,p) for p in ("TE","TM")}
        normal=wave["TM"]-c*c*wave["TE"]
        b=h*(1-1/eps)
        prediction=-1j*K*s*s*b/(2*c)
        analytic_normal_twin=-1j*K*s*s*(b-2*h*(1-1/other))/(2*c)
        rows.append(dict(h=h, TE_twin_difference=float(abs(wave["TE"]-twin["TE"])),
                         TM_twin_difference=float(abs(wave["TM"]-twin["TM"])),
                         TE_diff_per_h2=float(abs(wave["TE"]-twin["TE"])/h**2),
                         TM_diff_per_h=float(abs(wave["TM"]-twin["TM"])/h),
                         predicted_TM_diff_per_h=float(abs(analytic_normal_twin)/h),
                         isolated_normal_relative_error=float(abs(normal-prediction)/abs(prediction))))
    return rows


def warped_interfaces(grid, phantom, thickness_scale):
    """Positive radial shell family, with the true old inner surface fixed in space."""
    outer,inner=(star_surface(grid, g["r"], np.asarray(g["modes"])) for g in phantom["surfaces"])
    gap=outer.r-inner.r
    gradient=outer.r[:,None]*outer.slope-inner.r[:,None]*inner.slope
    scale=thickness_scale
    r=inner.r+scale*gap
    surface=Surface(r,(inner.r[:,None]*inner.slope+scale*gradient)/r[:,None])
    return surface,inner,gap,gradient


def exterior_e(model,surf):
    """Physical outside E, including incident waves, for reciprocal receive/drive modes."""
    basis=model.grid.basis
    ell=basis.ell
    v,dv=radial(ell,model.k*surf.r,True)
    q=model.k*surf.r[:,None]
    ref=model.field_blocks[0][2]
    z0,dz0=radial(ell,np.array([model.k*ref]),True)
    scaling=1/(abs(z0[0])+abs(dz0[0]))
    cm,cn=np.split(model.coefficients[:2*model.m]*np.tile(scaling,2)[:,None],2)
    nr=(np.sqrt(ell*(ell+1))*basis.y*v/q)@cn
    out=basis.direction[:,:,None]*nr[:,None,:]
    for j in range(2):
        tang=-(v*basis.b[:,j])@cm+((dv+v/q)*basis.a[:,j])@cn
        out+=basis.frame[:,j,:,None]*tang[:,None,:]
    pts=model.centre+surf.r[:,None]*basis.direction
    return out+np.exp(1j*model.k*pts@model.tx.T)[:,None,:]*model.tx_pol.T


def templates(model,inner,gap):
    # Normal speed times area is exactly gap * r_inner^2 * dOmega.
    e=exterior_e(model,inner)
    n=model.grid.basis.direction-np.einsum("qj,qjd->qd",inner.slope,model.grid.basis.frame)
    n/=np.linalg.norm(n,axis=1)[:,None]
    normal=np.einsum("qd,qds->qs",n,e)
    tangent=e-n[:,:,None]*normal[:,None]
    weights=model.grid.weight*inner.r**2*gap*model.k**2/(4*np.pi)
    ut=np.einsum("q,qdr,qds->rs",weights,tangent,tangent)
    vn=np.einsum("q,qr,qs->rs",weights,normal,normal)
    return port_map(model.response,np.stack((ut,vn),axis=-1))[1]


def exact_jacobian(model,outer,inner,gap,dgap,scale,eps,geom_grid):
    """First three columns are log thickness, log contrast amplitude, contrast phase.

    Profile 3 translations, common breathing, 3 common shape modes, 2 independent
    thickness modes, and complex core permittivity.
    """
    p=14
    centre=np.zeros((3,p))
    centre[:,3:6]=np.eye(3)
    modes,grad=star_modes(geom_grid.basis)
    dge=[]
    for surface,iface in ((outer,0),(inner,1)):
        dr=np.zeros((len(gap),p))
        ds=np.zeros((len(gap),2,p))
        dr[:,6]=surface.r
        for j in range(3):
            dr[:,7+j]=surface.r*modes[:,j]
            ds[:,:,7+j]=grad[:,:,j]
        if iface==0:
            for col,v,dv in [(0,np.ones_like(gap),np.zeros_like(dgap)),
                             (10,modes[:,3],grad[:,:,3]),(11,modes[:,4],grad[:,:,4])]:
                dr[:,col]=scale*gap*v
                dgradient=scale*(dgap*v[:,None]+gap[:,None]*dv)
                ds[:,:,col]=(dgradient-surface.slope*dr[:,col,None])/surface.r[:,None]
        dge.append((dr,ds))
    de=np.zeros((2,p),complex)
    de[0,1:3]=[eps-1,1j*(eps-1)]
    de[1,12:14]=[1,1j]
    jac=model.jacobian(dge,de,centre)
    return port_map(model.response,jac)[1]


def inspect_group(phantom,degree,f,ports,do_profiles):
    grid=trace_grid(degree)
    d,pol=polar_modes(ports)
    c=np.asarray(phantom["centre"])
    ep,core=[complex(*x) for x in phantom["epsilon"]]
    _,inner,gap,dgap=warped_interfaces(grid,phantom,0.)
    base=Transmission([inner],[core],grid,K*f,c,d,pol,-d,pol)
    w0=port_map(base.response)
    uv=templates(base,inner,gap)
    u,v=uv[...,0],uv[...,1]
    slope=(ep-1)*u+(1-1/ep)*v
    normal_factor=(ep-1)**2/ep**2
    ix=np.triu_indices(len(w0))
    rows,full={},{}
    scales=(0.,1/32,1/16,1/8,1/4,1/2,1.) if do_profiles else (0.,1/16,1.)
    for scale in scales:
        outer,inner,gap,dgap=warped_interfaces(grid,phantom,scale)
        model=Transmission([outer,inner],[ep,core],grid,K*f,c,d,pol,-d,pol)
        raw=port_map(model.response)
        if scale==0.:
            zeros=[(np.zeros_like(gap),np.zeros_like(dgap))]*2
            dgeom=[(gap,(dgap-inner.slope*gap[:,None])/inner.r[:,None]),zeros[1]]
            dz=model.tangent(dgeom,np.zeros(2),np.zeros(3))
            dw=port_map(model.response,dz[...,None])[1][...,0]
            rows[0.] = dict(h=0., tangent_relative=float(np.linalg.norm((dw-slope)[ix])/np.linalg.norm(dw[ix])),
                             zero_layer_sigma=rms((w0-raw)[ix])/SIGMA)
        else:
            rem=(raw-w0)-scale*slope
            rows[scale]=dict(h=scale,remainder_sigma=rms(rem[ix])/SIGMA,
                             remainder_over_h2=float(rms(rem[ix])/(scale*scale*SIGMA)),
                             linearization_relative=float(np.linalg.norm(rem[ix])/np.linalg.norm((raw-w0)[ix])))
        if do_profiles and scale in (1/16, 1.):
            j=exact_jacobian(model,outer,inner,gap,dgap,scale,ep,grid)
            g=(ep-1)*scale*(u+v/ep**2)
            # Exact cancellation of the product t*(epsilon-1); matrix profile also removes all
            # finite-wave nuisance columns. Proxy columnnorm can differ at finite thickness.
            proxy=np.stack((normal_factor*scale*v,g,1j*g),axis=-1)
            full[scale]=dict(jac=pack(j),proxy=pack(proxy),wave=raw)
    return rows,full


def run():
    start=perf_counter()
    phantom=control_geometry(2)
    # Explicit old packet ID. The return waves are independent Cartesian electric/magnetic dipoles.
    source=OUT/"vector_sealed/ifrank26_vec_blind_03_loaded_w3.npz"
    with np.load(source,allow_pickle=False) as old:
        published={k:old[k] for k in ("base_clean","base_obs","new_clean","new_obs","new_ratio","new_directions")}
    groups=dict(base=(1.,POSITIONS),historic_new=(float(published['new_ratio']),published["new_directions"]),
                oblique=EXTRA["oblique"])
    ledger,derivatives,archive={}, {}, {}
    for name,(f,pos) in groups.items():
        ledger[name]={}
        for degree in (6,8):
            rows,profiles=inspect_group(phantom,degree,f,pos,degree==8)
            ledger[name][degree]=list(rows.values())
            if not profiles:
                continue
            for h,v in profiles.items():
                derivatives[name,h]=v
                for label,arr in v.items():
                    archive[f"{name}_{h:g}_{label}"]=arr
    comparisons={}
    for h in (1/16,1.):
        for label,groups_used in (("base",["base"]),("repeat",["base","base"]),
                                  ("historic_new",["base","historic_new"]),("oblique",["base","oblique"])):
            jac=np.vstack([derivatives[n,h]["jac"] for n in groups_used])
            proxy=np.vstack([derivatives[n,h]["proxy"] for n in groups_used])
            comparisons[f"{h:g}_{label}"]=condition(jac,proxy)
    against={}
    for label,key in (("base","base"),("historic_new","new")):
        x=derivatives[label,1.]["wave"]
        ind=np.triu_indices(len(x))
        against[label]=dict(clean_receive_sigma=rms(x[ind]-published[key+"_clean"])/SIGMA,
                            noisy_receive_sigma=rms(x[ind]-published[key+"_obs"])/SIGMA)
        archive[label+"_historic_mfs_clean"]=published[key+"_clean"]
        archive[label+"_historic_noisy"]=published[key+"_obs"]
    gram=trace_grid(8)
    outer,inner,gap,dgap=warped_interfaces(gram,phantom,1.)
    thick=gap/np.sqrt(1+np.sum(inner.slope**2,axis=1))
    report=dict(object="ifrank26_vec_blind_03_loaded_w3", exposed_prior_study=True, phantom=phantom,
                normal_gap_min_max=[float(thick.min()),float(thick.max())],
                radial_gap_min_max=[float(gap.min()),float(gap.max())],
                nominal_internal_phase_max=float(K*abs(np.sqrt(complex(*phantom['epsilon'][0])))*thick.max()),
                proper_complex_sigma=SIGMA,film=film_witness(), curves=ledger, finite_profiles=comparisons,
                comparison_to_saved_MFS=against,seconds=perf_counter()-start)
    (HERE/"thin_layer.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"thin_layer_raw.npz",**archive)
    print(json.dumps(dict(physical=against, profiles=comparisons, curves=ledger["base"],seconds=report["seconds"]),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--film",action="store_true")
    options=parser.parse_args()
    if options.film:
        print(json.dumps(film_witness(),indent=2))
    else:
        run()
