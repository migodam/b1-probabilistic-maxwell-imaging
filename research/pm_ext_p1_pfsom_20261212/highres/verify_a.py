"""Online-only identities on the nominal training load matrices and two analytic counterexamples."""
from run_a import BASE,Trial, np, ACTIVE, coded, FIT_FREQS, HERE, take_upper, json
from current_a import Band, physical_current, load_transfer, loaded_tangent, PASSIVE, lowpass
from scipy.linalg import svdvals
import csv

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-25))

def complex_normal(rng,shape):
    return rng.normal(size=shape)+1j*rng.normal(size=shape)

def hand():
    a,b,q=.17+.09j,-.12j,(.12+.07j)**2
    g=np.array([0.,.51j,-.63])
    y=a+q*g/(1-b*g)
    mat=np.column_stack((np.ones(3),g,g*y))
    aa,h,bb=np.linalg.solve(mat,y)
    y2=a+(-.12-.07j)**2*g/(1-b*g)
    v=np.prod([g[i]-g[j] for i in range(3) for j in range(i)])
    B=np.array([1.,1j])
    P=np.eye(2)-np.outer(B.conj(),B)/2
    feedback=-np.outer(B,B)
    test=dict(three_load_error=rel(np.array([aa,h+aa*bb,bb]),np.array([a,q,b])),
              determinant_error=rel(np.linalg.det(mat),q*v/np.prod(1-b*g)),
              sign_gap=float(np.linalg.norm(y-y2)),dark_input=float(np.linalg.norm(feedback@P)),
              dark_output=float(np.linalg.norm(P@feedback)),wrong_dim=1,correct_dim=2)
    assert max(test[k] for k in ['three_load_error','determinant_error','sign_gap','dark_input'])<1.e-11
    assert test['dark_output']>1.
    return test

def verify():
    trial=Trial('four_cubes',70,'pf',48.)
    rng=np.random.default_rng(20261212)
    x=rng.uniform(.015,.08,12**3)
    results=[]
    for fi,f in enumerate(trial.models):
        gamma=trial.gamma[fi]
        s,_,cache,rho=f.evaluate(x)
        y=coded(s,gamma)
        j=physical_current(f,x,cache)
        common=Band(f,x,cache,y,gamma,'pf')
        ss=common.s0+common.c@j
        s=(s+s.T)/2
        w=load_transfer(s,ACTIVE,gamma)
        zw=common.expand(j,w)
        classical=Band(f,x,cache,y,gamma,'som')
        ft=Band(f,x,cache,y,gamma,'tsom')
        common.refresh()
        p=complex_normal(rng,j.shape)
        a=complex_normal(rng,(16,16))
        r=complex_normal(rng,zw.shape)
        qi=common.q
        chi=np.tile(f.alpha*x,3)[:,None]
        ds=common.cq@a
        ds=(ds+ds.T)/2
        eps=1.e-3
        diff=take_upper(coded(s+eps*ds,gamma)-coded(s-eps*ds,gamma))/(2*eps)
        l=loaded_tangent(common.cq,w)
        z=complex_normal(rng,zw.shape)
        z0=z-qi@(qi.conj().T@z)
        field=classical.green(zw)
        yref=classical.observe(zw)
        v0=common.s0[ACTIVE]@classical.w0
        dg0=classical.green(z0)
        gfree=np.concatenate([f._apply_green(q.T.reshape(-1,3,12,12,12).astype(np.complex64)).reshape(q.shape[1],-1).T
                              for q in np.split(z0,6,axis=1)],axis=1)
        u=lowpass(z)
        result=dict(ghz=f.freq, original_residual=rho,S_match=rel(ss,s),matched_eq=rel(chi*(common.inc+common.green(j)),j),
            loaded_eq=rel(chi*(classical.inc+field),zw),load_waves=rel(take_upper(yref),take_upper(y-v0)),
            receive_svd=rel(classical.j,zw),pf_linear=rel(l@a.ravel(),diff),
            green_dark=rel(dg0,gfree),green_dot=rel(np.vdot(r,classical.green(z)),np.vdot(classical.green(r.conj()).conj(),z)),
            fourier_projector=rel(lowpass(u),u),tsom_lock=rel(ft.observe(ft.j),ft.data),
            pf_lock=rel(common.project(common.project(p)),common.project(p)),
            qr_gram=rel(qi.conj().T@qi,np.eye(16)),
            pf_dot=rel(np.vdot(common.observe(p),common.linear),np.vdot(p,common.back(common.linear))),
            som_dot=rel(np.vdot(classical.observe(z),classical.data),np.vdot(z,classical.back(classical.data))))
        assert max(v for k,v in result.items() if k!='ghz')<2.e-5,result
        results.append(result)
        print(result,flush=True)
    path=HERE/'evidence'
    path.mkdir(exist_ok=True)
    (path/'operator_check.json').write_text(json.dumps(dict(identities=hand(),on_grid=results),indent=2)+'\n')
if __name__=='__main__':
    verify()
