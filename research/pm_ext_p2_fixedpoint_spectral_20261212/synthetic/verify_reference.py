"""Independent direct and full FFT transformed-state validation. No fitted labels."""
from invert import *
from scipy.linalg import solve
from contract import load_states,candidate_codebooks

def rel(x,y):
    return float(norm(x-y)/max(norm(y),1e-30))

def test():
    # Deliberately nonuniform, complex reciprocal, noncommuting toy.
    rng = np.random.default_rng(1288)
    p,n = 3,9
    def mat(a,b):
        return rng.standard_normal((a,b))+1j*rng.standard_normal((a,b))
    L = mat(n,n)
    G = .15*(L+L.T)+.7j*np.eye(n)
    B = .2*mat(n,p)
    X = np.diag(np.linspace(0,8,n)*(1+.02j))
    Z0 = np.eye(p)+.03*np.ones((p,p))
    Y = np.diag([.4,1.,1.5])
    U = solve(np.eye(p)+Y@Z0,Y)
    I = np.eye(n)
    H = -.4j*B.T
    J = solve(I-X@G,X@B)
    D = H@J
    Gv = G-B@U@H
    Jv = solve(I-X@Gv,X@B)
    Dv = H@Jv
    T = np.linalg.inv(np.eye(p)+U@D)
    toy = dict(current=rel(Jv,J@T), port=rel(Dv,D@T),
               back_current=rel(Jv@np.linalg.inv(np.eye(p)-U@Dv),J),
               back_port=rel(Dv@np.linalg.inv(np.eye(p)-U@Dv),D),
               wrong_order=rel(np.linalg.inv(np.eye(p)+U@D)@D,Dv))
    assert max(toy[k] for k in toy if k!='wrong_order') < 1e-12 and toy['wrong_order']>1e-3
    # Four physical frequencies, including actual G_v. Additional code transform to raw waves.
    rows = []
    for freq in FIT_FREQS:
        fx = Fixture(GRID,freq)
        xyz = fx.points
        x = .1+1.8*np.exp(-np.sum((xyz-[.05,-.14,.03])**2,axis=1)/.08)
        s,_,c,res = fx.evaluate(x)
        ref = Reference(fx,s,True)
        j = (fx.alpha*np.repeat(x,3))[:,None]*to_columns(c['fields'])
        # Direct matched solve with excitation B, fully independent of T.
        e2,errors = fx._field_solutions(x,fx._B,None,matched=True)
        j2 = (fx.alpha*np.repeat(x,3))[:,None]*to_columns(e2)
        Dv = ref.H @ j2
        Dback = Dv @ np.linalg.inv(EYE - ref.U@Dv)
        back = EYE - 2*np.linalg.inv(EYE+fx._Z0+Dback)
        code = next(candidate_codebooks())
        gamma = load_states(code,freq)
        a,b = mat(3*GRID**3,16),mat(3*GRID**3,16)
        cie = ref.cie()
        lhs,rhs = np.vdot(a,cie.green(b)),np.vdot(cie.green_adjoint(a),b)
        row = dict(GHz=freq,open_residual=res,loaded_residual=float(max(errors)),
                   current=rel(j2,j@ref.T),port=rel(Dv,ref.obs),
                   restored_S=rel(back,s),restored_wave=rel(coded(back,gamma),coded(s,gamma)),
                   cie_adjoint=float(abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30)))
        assert max(v for k,v in row.items() if k!='GHz') < 3e-5
        rows.append(row)
    return dict(toy=toy,fft=rows)

if __name__=='__main__':
    report = test()
    write_json(HERE/'checks.json',report)
    print(json.dumps(report,indent=2))
