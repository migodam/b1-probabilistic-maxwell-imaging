"""Small independent checks on cubic-pulse PEC Green integrals, CPU only."""
import argparse,csv,itertools
from pathlib import Path
import numpy as np
from dyad import operator,operators


def _quad(n):
    p,w=np.polynomial.legendre.leggauss(n)
    return (p+1)/2,w/2


def _singular(h,k,epsb):
    # Trace of the direct singular kernel: (2 k^2 g - delta/epsb)/3.
    # Duffy integrates the remaining weak singularity of two equal cubes.
    u,w=_quad(14)
    x,y,z=np.meshgrid(u,u,u,indexing='ij')
    rho=h*x*np.sqrt(1+y*y+z*z)
    g=np.exp(1j*k*np.sqrt(epsb)*rho)/(4*np.pi*rho)
    F=24*h**3*x**2*(1-x)*(1-x*y)*(1-x*z)*g
    m=np.sum(F*np.einsum('i,j,k->ijk',w,w,w))
    return (2*k*k*m-1/epsb)/3


def _reference(x,y,h,L,k,epsb,N=2,q=4):
    """Lossy, absolutely convergent image lattice with distinct quadrature.

    This test uses the outgoing Helmholtz potential and PEC reflection signs.
    No modal sums or heat kernel functions enter here.
    """
    u,w=_quad(q);w=np.tile(w*(1-u),2)
    u=np.r_[-u,u]
    offsets=h*np.stack(np.meshgrid(u,u,u,indexing='ij'),axis=-1).reshape(-1,3)
    weights=h**3*np.einsum('a,b,c->abc',w,w,w).ravel()
    sig=np.array(list(itertools.product((-1,1),repeat=3)))
    shifts=np.array(list(itertools.product(range(-N,N+1),repeat=3)))
    signs=np.tile(sig,(len(shifts),1))
    moments=np.prod(signs,axis=1)[:,None]*signs
    delta=x-y*signs-2*L*np.repeat(shifts,len(sig),axis=0)
    singular=np.linalg.norm(delta,axis=1)<1.e-12
    Z=np.zeros((3,3),complex)
    if singular.any():
        assert singular.sum()==1 and np.array_equal(x,y)
        Z+=np.eye(3)*_singular(h,k,epsb)
    delta=delta[~singular];moments=moments[~singular]
    K=k*np.sqrt(epsb)
    for j in range(0,len(delta),32):
        diff=delta[j:j+32,None,:]+offsets
        p=np.linalg.norm(diff,axis=2)
        g=np.exp(1j*K*p)/(4*np.pi*p*epsb)*weights
        b=(1j*K-1/p)/p
        isotropic=np.sum(g*(K*K+b),axis=1)
        outer=np.einsum('lni,lnj,ln->lij',diff,diff,g*(K*K+3*b)/(p*p))
        Z+=np.sum((isotropic[:,None,None]*np.eye(3)-outer)*moments[j:j+32,None,:],axis=0)
    return Z


def pulses(x,h):
    return np.repeat(x,3,axis=0),np.repeat(np.broadcast_to(h,(len(x),)),3),np.tile([0,1,2],len(x))


def verify():
    if not __debug__:raise RuntimeError('Use ordinary Python without -O')
    checks=[]
    def check(tag,v,tol):
        val=float(v)
        assert np.isfinite(val) and val<tol,(tag,val,tol)
        checks.append(dict(test=tag,measured=val,strict_upper=tol))
    L=np.array([1.,1.075,.95])
    k0=np.pi*np.linalg.norm(1/L[:2])
    # Two non-aligned boxes. The first one is close to a wall.
    x=np.array([[.081,.289,.212],[.290,.521,.398]])
    small=pulses(x,.055)
    k=8.;epsb=.63+2.16j
    reference=operator(*small,L,k,epsb)
    for j in (0,1):
        Z=_reference(x[0],x[j],.055,L,k,epsb,2,5) if j else _reference(x[0],x[j],.055,L,k,epsb,1,6)
        check('image_'+('off_diagonal' if j else 'self'),np.max(abs(Z-reference[:3,3*j:3*j+3])),2.e-10)
    # Combined near- and far-field check with variable pulse widths.
    x=np.array([[.081,.289,.212],[.28,.521,.398],[.252,.203,.314],
                [.421,.339,.564],[.421,.422,.564],[.715,.062,.842]])
    h=np.array([.068,.061,.082,.083,.083,.0185])
    varied=pulses(x,h)
    k=1.035*k0;epsb=1.+1j/300
    vals=[operator(*varied,L,k,epsb,level=s) for s in range(3)]
    G=vals[0]
    check('level_0_vs_2',np.max(abs(G-vals[2])),2.e-11)
    check('level_1_vs_2',np.max(abs(vals[1]-vals[2])),2.e-11)
    check('reciprocity',np.max(abs(G-G.T)),2.e-13)
    # Reassemble mixed orientations independently by permuting all spatial axes.
    seq=np.array([2,0,1])
    coords,widths,axes=varied
    GP=operator(coords[:,seq],widths,np.argsort(seq)[axes],L[seq],k,epsb)
    check('axis_permutation',np.max(abs(GP-G)),2.e-12)
    # Strict passivity of this independent pulse set and compressed inequality.
    ev=np.linalg.eigvalsh((G-G.conj().T)/(2j)-epsb.imag*(G.conj().T@G))
    check('negative_of_minimum_passive_margin',-ev[0],0.)
    check('unit_change',np.max(abs(G-operator(.1*coords,.1*widths,axes,.1*L,k*10,epsb))),2.e-12)
    low=operator(*varied,L,k0*.7,epsb)
    check('negative_of_subresonant_mutual_norm',-np.linalg.norm(low[:3,3:6]),-1.e-8)
    # Reference additivity, face-sharing and self terms.
    h0=.162
    x0=np.array([[.42,.34,.26]])
    coarse=pulses(x0,h0)
    base=operator(*coarse,L,k,epsb)
    for n in (2,3):
        dx=(np.arange(n)+.5)/n-.5
        y=x0+h0*np.array(list(itertools.product(dx,repeat=3)))
        tiny=pulses(y,h0/n)
        T=operator(*tiny,L,k,epsb)
        z=T.reshape(n**3,3,n**3,3).sum((0,2))/n**3
        check('subdivision_'+str(n),np.max(abs(base-z)),1.e-11)
    # Electrostatic self term in a box, shrinking pulse at fixed k.
    x0=np.array([[.337,.482,.583]])
    B=operator(*pulses(x0,1.e-4),L,.01,epsb)
    check('static_self',np.max(abs(B+np.eye(3)/(3*epsb))),2.e-10)
    # Exact isolated pole. The TM_110 electric field has just the z component.
    e=np.sqrt(4/np.prod(L))*np.prod(np.sinc(h[:,None]/(2*L[:2]))*
        np.sin(np.pi*x[:,:2]/L[:2]),axis=1)*h**1.5
    f=np.zeros(len(h)*3);f[2::3]=e
    R=np.outer(f,f)
    for Q,A in zip([300,1000,100000],operators(*varied,L,k0,1.+1j/np.array([300,1000,100000]))):
        gap=np.linalg.norm(A.imag/Q-R)/np.linalg.norm(R)
        check('TM110_residue_Q'+str(Q),gap,2000./Q**2)
    # False pole of the scalar lattice. This index has no electric eigenfield.
    G=operator(*varied,L,np.pi/L[0],1.+0j)
    check('excluded_one_index_norm',np.linalg.norm(G),10.)
    try:operator(*varied,L,k0,1.+0j)
    except ValueError as ex:
        if 'exact pole' not in str(ex):raise
    else:raise AssertionError('genuine undamped cavity pole must be excluded')
    return checks


def comparison():
    """Isolate the effect of removing high transverse and longitudinal fields.

    No fitted objects or labels are used. Keep a tiny interior test stencil so
    the result can be verified on a laptop. Use the actual spatial port array.
    """
    from field import basis
    # Original array and eight cube bases in the same 0.30-wide region.
    X,h,a,L=basis(2,roi=.30,p=.094)
    m=24
    assert len(X)==m+18
    Q=300.;bg=1.+1j/Q
    ratio=np.array([1.022])
    k0=np.pi*np.linalg.norm(1/L[:2]);W=ratio*k0
    # The k->0 limit contains exactly the longitudinal projector scaled by
    # -1/epsb. The transverse residual is bounded analytically.
    Gstat=operator(X,h,a,L,1.e-5,bg)
    assert 1.e-10/(k0*k0-1.e-10*abs(bg))<6.e-12
    trans=[];long=[]
    for idx in np.ndindex(8,8,8):
        p=np.pi*np.array(idx)/L
        n2=p@p
        if np.count_nonzero(p)<2:continue
        f=np.sqrt(h**3*np.prod(np.where(p>0,2.,1.)/L))*np.prod(np.sinc(h[:,None]*p/(2*np.pi)),axis=1)
        f*=np.prod(np.where(a[:,None]==np.arange(3),np.cos(X*p),np.sin(X*p)),axis=1)
        if not np.all(p):
            trans.append((n2,f*(p[a]==0)))
        else:
            u=p/np.sqrt(n2)
            v=np.cross(u,[1.,0.,0.]);v/=np.linalg.norm(v)
            trans.extend([(n2,f*v[a]),(n2,f*np.cross(u,v)[a])])
            long.append((n2,f*u[a]))
    trans.sort(key=lambda z:z[0]);long.sort(key=lambda z:z[0])
    assert min(8*np.pi/L)**2>max(trans[64][0],long[50][0])
    lam=np.array([t[0] for t in trans[:64]])
    phi=np.stack([t[1] for t in trans[:64]],axis=1)
    grad=np.stack([t[1] for t in long[:50]],axis=1)
    gl=-(grad@grad.T)/bg
    def blocks(A):
        v=A[:m,:m]
        b=A[:m,m:]
        t=A[m:,m:]
        return dict(vv=v,vp=b,pp=t,off_pp=t-np.diag(np.diag(t)),
                    pp_plus_compensation=t+np.eye(len(t))/3,tangent=b.T@b)
    out=[]
    for i,G in enumerate(operators(X,h,a,L,W,bg)):
        gt=(phi/(lam/W[i]**2-bg))@phi.T
        ref=blocks(G)
        for name,A in [('64T_50L',gt+gl),('64T_static',gt+Gstat),('50L_dynamic',G-Gstat+gl)]:
            diff={key:np.linalg.norm(v-ref[key])/np.linalg.norm(ref[key]) for key,v in blocks(A).items()}
            out.append(dict(ratio=ratio[i],Q=Q,method=name,**diff))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path)
    p.add_argument('--contrast',action='store_true')
    a=p.parse_args()
    if a.contrast:
        rows=comparison()
        for row in rows:print(row['method'],row['ratio'],*(f"{r:.6g}" for r in list(row.values())[3:]))
    else:
        rows=verify()
        for row in rows:print(row['test'],'%.8g'%row['measured'])
    if a.csv:
        with a.csv.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader();w.writerows(rows)


