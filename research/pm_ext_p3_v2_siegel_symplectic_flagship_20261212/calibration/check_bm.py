"""Mechanism examples and independent, deterministic differential checks."""
from common_rf import *
from bm import solve_bm,verify_upper,grounded_certificate,project,unit,hessian
from solve_rf import exact_ring2
from score_rf import exact_scores
from itertools import product
from numpy.linalg import norm
from time import perf_counter


def check():
    start=perf_counter()
    rng=np.random.default_rng(734)
    cases=[]
    for n in (5,8,11):
        for rep in range(6):
            A=rng.normal(size=(n,n));i,j=np.indices((n,n))
            C=((A+A.T)/2)*(np.minimum(abs(i-j),n-abs(i-j))<=2)
            np.fill_diagonal(C,0)
            V=unit(rng.normal(size=(n,4)))
            U=project(V,rng.normal(size=(n,4)));U/=norm(U)
            grad=lambda v:project(v,2*(C@v))
            obj=lambda v:np.sum(v*(C@v))
            h=2.e-5
            vp=unit(V+h*U);vm=unit(V-h*U)
            delta=abs((obj(vp)-obj(vm))/(2*h)-np.sum(grad(V)*U))
            H=hessian(C,V,U);Hd=project(V,(grad(vp)-grad(vm))/(2*h))
            he=norm(H-Hd)/max(norm(H),1.e-30)
            assert delta<1.e-7 and he<1.e-7
            signs=np.array([[1.,*v] for v in product([1.,-1.],repeat=n-1)])
            best=max(np.sum((signs@C)*signs,axis=1))
            s=exact_ring2(C)
            opt,val=exact_scores(C,{'s':s});assert opt['s']==1 and abs(best-val)<1.e-11
            x=solve_bm(C)
            ub=verify_upper(C,x['dual_factor'],x['dual_int'],x['scale'])
            assert ub>=best-1.e-13
            broken=x['dual_int'].copy();broken[0]-=1
            try:verify_upper(C,x['dual_factor'],broken,x['scale'])
            except ValueError:pass
            else:raise AssertionError('one-unit certificate corruption accepted')
            cases.append(dict(n=n,repeat=rep,grad_fd=delta,hessian_fd=he,exact=val,
                             brute_force=best,bm_upper=ub,tamper_rejected=1))
    write(HERE/'checks.csv',cases)
    K=np.eye(3)-np.ones((3,3))
    k=solve_bm(K,rank=2)
    assert abs(k['value']-3)<1.e-7 and k['rounded']==2
    n=64
    C=np.roll(np.eye(n),1,axis=1)+np.roll(np.eye(n),-1,axis=1)
    a=2*np.pi*np.arange(n)/n
    V=np.column_stack((np.cos(a),np.sin(a)))
    w=solve_bm(C,rank=2,start=V)
    good=solve_bm(C,rank=4,start='spectral')
    V3=np.column_stack((V,np.zeros(n)))
    U=np.zeros_like(V3);U[:,2]=1/np.sqrt(n)
    curvature=np.sum(U*hessian(C,V3,U))
    assert w['steps']==0 and w['rounded']==120 and good['rounded']==128 and curvature>0
    values=[]
    for lab,y in [('frustrated_K3',k),('twist_64',w),('spectral_64',good)]:
        values.append(dict(example=lab,**{q:y[q] for q in
                ('value','rounded','upper','grad','steps','stop','fit_s','round_s','cert_s')},
                out_of_plane_curvature=curvature if lab=='twist_64' else ''))
    write(HERE/'counterexamples.csv',values)
    print('18 derivative, discrete, and integer witness checks, plus K3 and 64-cycle',perf_counter()-start)


if __name__=='__main__':check()
