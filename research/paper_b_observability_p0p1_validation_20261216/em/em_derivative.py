"""Independent tetrahedral quadrature, metric differences and a basis check. No new field states."""
from em_checks import *
# Equal weights in the degree-two four-point rule on a tetrahedron.
LAMBDA=(1-1/np.sqrt(5))*np.ones((4,4))/4+np.eye(4)/np.sqrt(5)

def quadrature(a,ix,E):
    """Evaluate from oriented local scalar pairs instead of stored local Gram matrices."""
    g=a.grad[ix]
    h=scatter_vertex(E,a.ix[ix])
    extra=scatter_vertex(E,a.ig[ix]) if hasattr(a,'ig') else np.zeros_like(h)
    U=np.zeros((len(g),4,3,12),complex)
    curl=np.zeros((len(g),3,12),complex)
    for e,(i,j) in enumerate(zip(*np.triu_indices(4,1))):
        U[:,i]+=g[:,j,:,None]*(h[:,e,:]+extra[:,e,:])[:,None]
        U[:,j]+=g[:,i,:,None]*(extra[:,e,:]-h[:,e,:])[:,None]
        curl+=2*np.cross(g[:,i],g[:,j])[:,:,None]*h[:,e,None,:]
    val=(LAMBDA@U.reshape(len(g),4,36)).reshape(len(g),4,3,12)
    return val,curl

def verify_derivatives(a,f,bg,h=2.e-5):
    t=start();out=path(a.arm,a.level,f,bg)
    z=load(out)
    E=load(RUN/'fields'/out.name)['E']
    roi=np.arange(a.first,len(a.tet));Q,_=quadrature(a,roi,E)
    field=Q.reshape(len(roi),12,12)
    q=2j*np.pi*f/3000/ETA
    dz=np.zeros((512,12,12),complex)
    np.add.at(dz,a.cell,(-q*.25*a.vol[roi,None,None])*(field.swapaxes(1,2)@field))
    if a.half:dz.reshape(-1,8,12,12)[:,:4]=dz.reshape(-1,8,12,12)[:,7:3:-1]
    dg=np.zeros_like(z['dg'])
    for r in range(12):
        motion=strip_motion(a,r)
        chosen=np.flatnonzero(np.any(motion[a.tet]!=0,axis=(1,2,3)))
        # Local covariant transformation only. No shifted strips or target are generated.
        U,B=quadrature(a,chosen,E)
        P=motion[a.tet[chosen]]
        L=np.einsum('tian,tib->atnb',P,a.grad[chosen])
        for direction in range(2 if a.half else 4):
            def tensors(step):
                A=np.eye(3)+step*L[direction]
                J=inv(A)
                d=np.linalg.det(A)[:,None,None]
                return A.swapaxes(1,2)@A/d,(J@J.swapaxes(1,2))*d
            A1,C1=tensors(h);A2,C2=tensors(-h)
            vol=a.vol[chosen,None,None]/(2*h)
            ba=((A1-A2)*vol)@B
            cu=(((C1-C2)*vol)[:,None,:,:]@U).reshape(-1,12)
            y=-B.reshape(-1,12).T@ba.reshape(-1,12)/(2j*np.pi*f/3000*ETA)
            y-=q*.25*U.reshape(-1,12).T@cu
            dg[4*r+direction]=y*(2 if a.half else 1)
    norms=norm(z['dg'].reshape(48,-1),axis=1)
    active=norms>1.e-12
    err=norm((dg-z['dg']).reshape(48,-1),axis=1)
    row=dict(arm=a.arm,level=a.level,frequency_mhz=f,background=bg,geometry_step=h,
          material_quadrature=rel(dz,z['dz']),shape_quotient=rel(dg,z['dg']),
          shape_column_max=float(np.max(err[active]/norms[active])),
          active_shape_columns=int(sum(active)),
          analytic_zero_max=float(np.max(norms[~active],initial=0.)),**timer(t))
    assert row['material_quadrature']<1.e-10 and row['shape_quotient']<1.e-6,row
    return row

def extra_moments():
    # Edge coordinate t in [0,1]. On this edge alone, N dot dr=1 and
    # grad(lambda_i lambda_j) dot dr=1-2t. The two moments are independent.
    t,w=np.polynomial.legendre.leggauss(5);t=(1+t)*.5;w*=.5
    basis=np.stack([np.ones_like(t),1.-2*t])
    moments=(basis*w)@basis.T
    assert norm(moments-np.diag([1.,1./3.]))<1.e-12
    return moments

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--level',nargs='+',default=ALL)
    p.add_argument('--arm',nargs='+',default=['S1','S2'])
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    print('edge moments',extra_moments())
    rows=[]
    for l,n in itertools.product(args.level,args.arm):
        a=system(n,l)
        for b in ('empty','sphere'):
            diag=verify_derivatives(a,3000,b)
            print(diag,flush=True);rows.append(diag)
        del a;gc.collect()
    sheet(args.out/'derivative_checks.csv',rows)
