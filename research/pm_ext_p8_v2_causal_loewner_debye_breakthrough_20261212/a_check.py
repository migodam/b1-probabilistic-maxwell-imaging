"""Algebra tests on synthetic basis functions only. No network data."""
from a_solve import HERE, np, criterion
from a_model import hankel, vf
import json


def test():
    rng=np.random.default_rng(1208)
    tests=[]
    for n in [2,4]:
        U=rng.standard_normal((n,n))
        U=(U+U.T)/2
        c=U[np.triu_indices(n)]
        # A real single pole has P=I/(2a), Q=C.T C/(2a).
        for a in [.0001,.15,4.]:
            h=hankel([-a+0j],c[None],n)
            target=np.linalg.svd(U,compute_uv=False)/(2*a)
            rel=float(np.linalg.norm(h-target)/np.linalg.norm(target))
            assert rel < 1e-11
            tests.append(dict(n=n,damping=a,relative=rel))
    # A real conjugate pair has eigenvalues of PQ independent of a similarity.
    from scipy.linalg import solve_continuous_lyapunov as lyap
    p=-.024+2.55j
    A=np.array([[p.real,-p.imag],[p.imag,p.real]])
    B=np.array([[1.],[0.]])
    C=np.array([[.56,-.48]])
    T=np.array([[1.5,-.8],[.31,.47]])
    A=T@A@np.linalg.inv(T)
    B=T@B
    C=C@np.linalg.inv(T)
    P=lyap(A,-B@B.T)
    Q=lyap(A.T,-C.T@C)
    v=np.sqrt(np.sort(np.linalg.eigvals(P@Q)))[::-1]
    expected=hankel([p],np.array([[.28],[.24]]),1)
    compare=float(np.linalg.norm(v-expected)/np.linalg.norm(expected))
    assert compare<1e-10
    # Positive-real physical load with a weak, narrow resonance that a hard
    # floor necessarily disallows when the background dominates.
    p=-.006+2.2125j
    c=np.array([[1.],[0.],[0.],[.006*.006],[0.]])
    model=[p]
    y=vf.basis(1j*np.linspace(.5,4,141),model)@c
    active=criterion(model,c,1,np.median(abs(y)))[0]
    assert active["reject"] and vf.audit(model,c,1)[0]["certified"]
    return dict(real_pole=tests,complex_pair_similarity_relative=compare,
                physically_possible_rejected_group=active,
                max_grid_contrast=float(np.max(abs(y-1))),
                center_contrast=abs((vf.basis(np.array([1j*p.imag]),model)@c).item()-1))

if __name__=="__main__":
    d=test()
    print(d)
    (HERE/"evidence"/"a_fit_checks.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
