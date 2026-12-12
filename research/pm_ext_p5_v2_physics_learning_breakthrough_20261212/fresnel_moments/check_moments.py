"""Deterministic algebraic examples, with no access to Fresnel inputs or scores."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from polybox import rows,project


def enumerate_faces(v,z,A):
    """Solve a tiny constrained least-squares problem by enumerating box faces."""
    candidates=[]
    for face in product((-1,0,1),repeat=z.size):
        tag=np.array(face)
        free=tag==0
        q=np.where(tag==1,7.,0.)
        q[free]=v[free]
        R=A[:,free]
        q[free]+=np.linalg.lstsq(R,A@(z-q),rcond=1.e-12)[0]
        if q.min()<-1.e-11 or q.max()>7.+1.e-11 or abs(A@(z-q)).max()>1.e-11:
            continue
        candidates.append(q)
    return min(candidates,key=lambda y:np.linalg.norm(y-v)),len(candidates)


def checked(b,v,A):
    y,lm,d=project(b,v,A)
    assert d["converged"]
    mask=b>0
    assert not y[~mask].any()
    kkt=abs(y[mask]-np.clip(v[mask]+A[:,mask.ravel()].T@lm,0.,7.)).max(initial=0.)
    assert kkt<1.e-11
    assert abs(A@(y-b).ravel()).max()<1.e-10
    return y,dict(**d,kkt_inf=float(kkt))


def check():
    A=rows(24)
    out={}
    z=np.array([.12,3.7,5.6,4.3,.28,2.])
    v=np.array([7.,0.,2.,0.,7.,0.])
    assert np.isclose(v.sum(),z.sum())
    M=A[:,np.arange(6)*3]
    y,d=checked(z,v,M)
    ref,n=enumerate_faces(v,z,M)
    assert np.allclose(ref,y,atol=1.e-11,rtol=0.) and d["rank"]==3 and d["free"]<len(y)
    out["rank_deficient"]=dict(**d,free_face_error_inf=float(max(abs(y-ref))),
                                      feasible_faces=n,enumeration_size=3**len(y))
    rng=np.random.default_rng(73013)
    z=np.zeros(24**3)
    i=rng.choice(len(z),32,replace=False)
    z[i]=rng.uniform(2.5,4.5,size=len(i))
    v=z.copy()
    v[i]+=.11*rng.normal(size=len(i))
    v[i]-=(v.sum()-z.sum())/len(i)
    y,d=checked(z,v,A)
    H=A[:,i]
    exact=v[i]+H.T@np.linalg.solve(H@H.T,H@(z-v)[i])
    assert np.allclose(y[i],exact,atol=1.e-11,rtol=0.) and d["rank"]==10 and d["free"]==len(i)
    out["interior_full_rank"]=dict(**d,unconstrained_error_inf=float(max(abs(y[i]-exact))))
    b=np.zeros_like(z)
    _,out["empty"]=checked(b,b,A)
    w=np.ones(4)
    M=A[:,10:14]
    d=np.array([-1.,3.,-3.,1.])*.2
    y,info=checked(w,w+d,M)
    assert np.allclose(y,w+d,atol=1.e-14,rtol=0.)
    assert np.allclose(M@d,0.,atol=1.e-14,rtol=0.)
    # One real measured derivative J=[1,0,0,0], mu=1, exact tangent solve.
    J=np.array([[1.,0.,0.,0.]])
    h=np.linalg.solve(np.eye(4)+J.T@J,d)
    assert np.isclose(h.sum(),.1)
    r=M[3]
    tests=[]
    for k in [1.,.5,.25,.125,.0625]:
        wv=np.exp(1j*k*r)
        err=abs(wv@d)
        bound=abs(k*r)**3@abs(d)/6.
        assert err<=bound
        tests.append(dict(k=k,low_moment_response=float(err),third_order_bound=float(bound),
             filtered_response=float(abs(wv@h)),ratio_to_previous=tests[-1]["low_moment_response"]/err if tests else None))
    assert 7.99<tests[-1]["ratio_to_previous"]<8.01
    out["third_order"]=dict(**info,original_mass=float(d.sum()),filtered_mass=float(h.sum()),tests=tests)
    return out


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"moment_checks.json")
    args=parser.parse_args()
    report=check()
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Verified singular support, interior case, empty support, cubic limit and filter leakage.")
