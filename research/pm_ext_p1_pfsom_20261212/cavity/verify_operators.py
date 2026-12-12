"""Legal-only operator checks at a fixed material, before launching the paired inversion."""
from common import *
from current import Coded, PF, loaded_derivative, gain_and_basis


def rel(x,y):
    return float(np.linalg.norm(x-y)/max(1e-30,np.linalg.norm(y)))


def verify(geo):
    study = study_for(geo)
    case = ctl.Case(geo,COND,0)
    m = study.model
    A,gamma,y,sigma,_ = ctl.observation(study,case)
    S0,B,C,G,Q = effective_waves(m,A)
    rng = np.random.default_rng(6121201)
    x = .12+rng.uniform(0.,.2,216)
    J = solve_current(B,G,x)
    S = S0+C@J
    W = load_transfer(S,A,gamma)
    L = loaded_derivative(C@Q,W)
    V = gain_and_basis(L)[1]
    delta = rng.standard_normal((12,12))+1j*rng.standard_normal((12,12))
    dS = sym(C@Q@delta)
    h = .001
    diff = upper(load(S+h*dS,A,gamma)[0]-load(S-h*dS,A,gamma)[0]).ravel()/(2*h)
    Sref = z_to_s(m.forward(x)[0])[0]
    yref = load(Sref,A,gamma)[0]
    W0 = load_transfer(S0,A,gamma)
    jref = (J@W).transpose(1,0,2).reshape(len(J),-1)
    co = Coded(x,S0,B,C,G,A,gamma,yref)
    j0 = (J@W0).transpose(1,0,2).reshape(len(J),-1)
    r = rng.normal(size=jref.shape)+1j*rng.normal(size=jref.shape)
    p = rng.normal(size=jref.shape)+1j*rng.normal(size=jref.shape)
    v = co.project(p)
    b = {'geometry':geo,'setup_s':study.setup_seconds,
         'S_parent':rel(S,Sref),'max_symmetry':max(rel(S,S.T),rel(G,G.T)),
         'loaded_state':rel(vscale(x)*(co.B+co.propagate(jref)),jref),
         'coded_clean_current':rel(co.J,jref),'coded_clean_data':rel(upper(co.predict()),upper(yref)),
         'loaded_dot':rel(np.vdot(r,co.propagate(p)),np.vdot(co.adjoint(r),p)),
         'loaded_project':rel(co.project(v),v),'current_fd':rel(diff,L@delta.ravel()),
         'pf_kept':int(V.shape[1]),'rank_Q':int(Q.shape[1]),
         'ignored_current_change_with_code':rel(j0,jref)}
    assert max(b[k] for k in ('S_parent','max_symmetry','loaded_state','coded_clean_current',
                             'coded_clean_data','loaded_dot','loaded_project'))<1.e-9,b
    assert b['current_fd']<1.e-6,b
    print(b,flush=True)
    return b


if __name__=='__main__':
    with threadpool_limits(limits=1):
        data = [verify(name) for name in GEOS]
    (HERE/'evidence'/'operator_check.json').write_text(json.dumps(data,indent=2)+'\n')
