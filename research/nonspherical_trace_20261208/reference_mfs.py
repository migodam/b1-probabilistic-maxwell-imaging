"""Independent open Maxwell reference with Cartesian electric/dual dipoles."""

from time import perf_counter

import numpy as np
from scipy.linalg import lstsq

from generate_groups import K
from vector_reference import dipoles, directions, frame


def star_modes(u):
    x,y,z=u.T
    zz=np.zeros_like(x)
    modes=np.stack((x*x-y*y,3*z*z-1,2*x*y,2*x*z,2*y*z,
                    x**4+y**4+z**4-.6,x*(5*z*z-1),4*x*y*z,
                    (x*x-y*y)*(7*z*z-1),y*(5*x*x-1),z*(5*y*y-1),
                    x*z*(7*y*y-1),y*z*(7*x*x-1),x*y*(7*z*z-1)),axis=1)
    gradient=np.array(((2*x,-2*y,zz),(zz,zz,6*z),(2*y,2*x,zz),(2*z,zz,2*x),
                      (zz,2*z,2*y),(4*x**3,4*y**3,4*z**3),(5*z*z-1,zz,10*x*z),
                      (4*y*z,4*x*z,4*x*y),
                      (2*x*(7*z*z-1),-2*y*(7*z*z-1),14*z*(x*x-y*y)),
                      (10*x*y,5*x*x-1,zz),(zz,10*y*z,5*y*y-1),
                      (z*(7*y*y-1),14*x*y*z,x*(7*y*y-1)),
                      (14*x*y*z,z*(7*x*x-1),y*(7*x*x-1)),
                      (y*(7*z*z-1),x*(7*z*z-1),14*x*y*z))).transpose(2,1,0)
    return modes,gradient


def geometry(g,u):
    if callable(g):
        return g(u)
    if g["form"]=="star":
        amplitudes=np.asarray(g.get("modes",[]))
        values,derivative=star_modes(u)
        radius=g["r"]*np.exp(values[:,:len(amplitudes)]@amplitudes)
        log_grad=derivative[:,:,:len(amplitudes)]@amplitudes
    elif g["form"]=="rounded":
        rotation=np.asarray(g["rotation"])
        a=np.asarray(g["aspect"])
        v=u@rotation
        p=g["power"]
        power=np.sum((v/a)**p,axis=1)
        radius=g["r"]*power**(-1./p)
        log_grad=-((v**(p-1)/a**p)/power[:,None])@rotation.T
    else:
        raise ValueError("Unknown shape form")
    tan=frame(u)
    tan=tan+np.einsum("qtd,qd->qt",tan,log_grad)[:,:,None]*u[:,None]
    return radius,tan


def polarizations(surface_points, pattern, surfaces, centre):
    poles=surface_points
    uq=directions(poles,.34+.729*pattern)
    up=frame(uq)
    dense=directions(max(420,2*poles),.317+.11*pattern)
    sizes=[geometry(shape,dense)[0] for shape in surfaces]
    radii=[geometry(shape,uq)[0] for shape in surfaces]
    outside,inside=1.45+.045*(pattern%3),.655-.025*(pattern%3)
    if pattern>=10:
        layouts={10:(1.255,.785),11:(1.215,.82),12:(1.27,.8),13:(1.33,.755)}
        outside,inside=layouts[pattern]
    if pattern%2==0 or pattern>=10:
        raw=[(0,inside*radii[0])]
        if len(surfaces)==2:
            raw.extend(((1,outside*radii[0]),(1,inside*radii[1])))
        raw.append((len(surfaces),outside*radii[-1]))
    else:
        raw=[(0,np.full(poles,inside*min(sizes[0])))]
        if len(surfaces)==2:
            raw.extend(((1,np.full(poles,outside*max(sizes[0]))),
                        (1,np.full(poles,inside*min(sizes[1])))))
        raw.append((len(surfaces),np.full(poles,outside*max(sizes[-1]))))
    return [(j,centre[None]+r[:,None]*uq,up) for j,r in raw]


def assemble(surfaces, epsilon, centre, k, tx, pol, sample, cols):
    points=len(sample)
    width=4*len(cols[0][1])
    n=len(surfaces)
    sys=np.zeros((4*points*n,width*len(cols)),dtype=complex,order="F")
    rhs=np.zeros((len(sys),len(tx)),complex,order="F")
    eps=[1.+0j,*epsilon]
    for boundary,surface in enumerate(surfaces):
        radius,tangents=geometry(surface,sample)
        pos=centre[None]+radius[:,None]*sample
        rows=slice(4*points*boundary,4*points*(boundary+1))
        for j,(region,poles,row_pol) in enumerate(cols):
            if region not in (boundary,boundary+1):
                continue
            fields=dipoles(pos,(poles,row_pol),eps[region],k)
            parts=[np.einsum("qtd,qjbd->qtjb",tangents,x).reshape(2*points,width) for x in fields]
            sys[rows,j*width:(j+1)*width]=(1 if region==boundary else -1)*np.vstack(parts)
            del fields,parts
        if boundary==0:
            phase=np.exp(1j*k*(pos@tx.T))
            rhs[rows]=-np.vstack([(tangents@channel.T*phase[:,None]).reshape(-1,len(tx))
                                 for channel in (pol,np.cross(tx,pol))])
    return sys,rhs


def independent_response(surfaces, epsilon, centre, ratio, tx, pol, rx, receive,
                         poles, pattern, residual_check=True, driver="gelsy"):
    k=ratio*K
    t=perf_counter()
    n=len(surfaces)
    if n != len(epsilon):
        raise ValueError("Geometry and dielectric domains have different lengths")
    density=(2.1+.13*(pattern%3)) if n==1 else (2.42+.11*(pattern%3))
    sample=directions(int(np.ceil(density*poles)),.071+.453*pattern)
    cols=polarizations(poles,pattern,surfaces,centre)
    system,rhs=assemble(surfaces,epsilon,centre,k,tx,pol,sample,cols)
    norms=np.linalg.norm(system,axis=0)
    system/=norms[None]
    assemble_wall=perf_counter()-t
    ts=perf_counter()
    coefficients,_,rank,_=lstsq(system,rhs,cond=6e-13,lapack_driver=driver,
                               overwrite_a=True,overwrite_b=False,check_finite=False)
    solve_wall=perf_counter()-ts
    # GELSY can overwrite the scaled factor, so test independent test points.
    coefficients/=norms[:,None]
    defect=None
    if residual_check:
        test=directions(min(132,poles+24),1.37+.61*pattern)
        block,desired=assemble(surfaces,epsilon,centre,k,tx,pol,test,cols)
        defect=float(np.linalg.norm(block@coefficients-desired)/np.linalg.norm(desired))
    col_pos, col_pol=cols[0][1:]
    f=k*k/(4*np.pi)*np.exp(-1j*k*(rx@col_pos.T))
    electric=np.einsum("rd,jtd->rjt",receive,col_pol)
    magnetic=np.einsum("rd,rjtd->rjt",receive,np.cross(rx[:,None,None],col_pol[None]))
    readout=(f[:,:,None]*np.concatenate((electric,magnetic),axis=2)).reshape(len(rx),4*poles)
    matrix=readout@coefficients[:4*poles]
    return matrix,dict(engine="Cartesian electric/dual-dipole MFS",poles=poles,pattern=pattern,
                       scaled_lapack_driver=driver,oversampling=density,rank=int(rank),states=len(norms),
                       projection_rows=len(rhs),independent_test_jump_relative=defect,
                       assembly_seconds=assemble_wall,factorization_and_solve_seconds=solve_wall,
                       wall_seconds=perf_counter()-t)
