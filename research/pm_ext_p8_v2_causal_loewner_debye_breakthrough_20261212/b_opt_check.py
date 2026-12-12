"""Development-only analytic Gaussian, independent of the scored phantoms."""
from b_fit import fixtures, reconstruct, N, IX, FREQ, contract, RUN, BASE, debye
from time import perf_counter
import argparse
import numpy as np


def gaussian(fix,gamma):
    loc = fix[0].points
    a = np.exp(-np.sum(((loc-[.02,-.04,.01])/[.18,.20,.16])**2, axis=1))
    a[np.max(np.abs(loc),axis=1)>.52]=0.
    target = np.array([BASE-7.*a,30.*a,.9*a]).reshape(3,N,N,N)
    mat = np.array([debye(target,f,15e-12) for f in FREQ])
    std = contract.acquisition_times(70)["coded"]["thermal_sigma"]
    obs = []
    rng = np.random.default_rng(1776)
    i,j = contract.ACTIVE_UPPER
    for k,f in enumerate(fix):
        s, _, _, _ = f.evaluate(mat[k]/BASE-1)
        v = contract.coded(s,gamma[k])
        noise = std*(rng.normal(size=(24,10))+1j*rng.normal(size=(24,10)))
        v[:,i,j] += noise
        v[:,j,i] = v[:,i,j]
        obs.append(v)
    return target, mat, np.asarray(obs), std


def verify(fix, gamma):
    from b_fit_linear import (Woodbury, D, L, SIZE, RHO_G, RHO_X, SCALES, penalty,
                              half_gradient, model, tangent, reduced, expand)
    rng=np.random.default_rng(99173)
    estimates=[]
    for method in SCALES:
        ids=[1] if method=="ind" else [0,3,5]
        c,lo,hi=model(method,ids)
        p=len(lo)
        x=rng.uniform(.15,.25,(p,SIZE))
        h=rng.normal(size=x.shape)
        dt=1e-6
        err=abs(np.vdot(h,half_gradient(method,x,c))*2
                -(penalty(method,x+dt*h,c)-penalty(method,x-dt*h,c))/(2*dt))
        small=.02*(rng.normal(size=(len(ids),24,SIZE))+1j*rng.normal(size=(len(ids),24,SIZE)))
        inv=Woodbury(c,small,3.,method=="debye_L2")
        z=inv.solve(h)
        guess=(len(c)/6)*(RHO_X+3.)*z
        if method=="debye_L2":
            guess+=half_gradient(method,z,c)
        else:
            guess+=(len(c)/6)*RHO_G*(L @ z.T).T
        for t,k in zip(c,small):
            v=k @ (t @ z)
            guess+=np.outer(t.conj(),k.conj().T @ v).real
        residual=np.linalg.norm(guess-h)/np.linalg.norm(h)
        if err>5e-4 or residual>1e-9:
            raise ArithmeticError((method,err,residual))
        estimates.append(dict(method=method,penalty_abs_error=float(err),woodbury_error=float(residual)))
    # Full coded observation derivative on a smooth development-only positive medium.
    q=fix[3]
    units=np.asarray(SCALES["multi_JTV"])
    c=model("multi_JTV",[3])[0][0]
    coords=q.points[IX]
    field=np.exp(-20*np.sum(coords**2,axis=1))
    x=np.array([-.5,.75,.5,.5])[:,None]*field[None,:]+.003
    def scatter(v):
        return q.evaluate(expand((c@v)[None,:])[0],jac=True)[:2]
    s,ds=scatter(x)
    y=contract.coded(q.background_S,gamma[3])
    r,a,b=tangent(s,ds,gamma[3],y,.000212)
    g,_,_=reduced((r,a,b))
    errors=[]
    for k in range(4):
        h=np.zeros_like(x)
        h[k]=field * np.cos(3.5*coords[:,k%3])*.25
        dt=.001
        waves=[contract.take_upper(contract.coded(scatter(x+sgn*dt*h)[0],gamma[3])) for sgn in (1,-1)]
        fd=(waves[0]-waves[1])/(2*dt*.000212)
        part=a@(b@(c@h))
        err=float(np.linalg.norm(fd-part)/np.linalg.norm(fd))
        grad=float(abs(np.vdot(r,part).real-np.vdot(g,c@h).real)/max(1.,abs(np.vdot(r,part).real)))
        errors.append(dict(axis=k,relative_wave_fd=err,gradient_error=grad))
        if err>1e-3 or grad>1e-9:
            raise ArithmeticError(errors[-1])
    result=dict(regularizer=estimates,derivative=errors)
    contract.write_json(RUN/"trace"/"inverse_check.json",result)
    print(result)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--methods",nargs="+",default=["multi_JTV"])
    ap.add_argument("--tag",default="develop")
    ap.add_argument("--check-only",action="store_true")
    opt=ap.parse_args()
    fix=fixtures(opt.device, False)
    with np.load(RUN/"legal/design.npz") as design:
        gamma=design["gamma"]
    if opt.check_only:
        verify(fix,gamma)
        return
    target,mat,y,std=gaussian(fix,gamma)
    dest=RUN/"trace"
    dest.mkdir(parents=True,exist_ok=True)
    for method in opt.methods:
        t=perf_counter()
        logs=[]
        with (dest/f"gaussian_{opt.tag}_{method}.jsonl").open("w") as stream:
            eps,extra=reconstruct(method,fix,gamma,y,std,logs,stream)
        print(method,perf_counter()-t,np.linalg.norm(eps-mat)/np.linalg.norm(mat-BASE))
        if "theta" in extra:
            tt=target.copy()
            tt[0]-=BASE
            print("params",np.linalg.norm((extra["theta"]-target).reshape(3,-1),axis=1)/np.linalg.norm(tt.reshape(3,-1),axis=1))
        for rec in logs:
            print(rec["frequency_indices"],rec["trial"],round(rec["cost"],1),
                  round(rec.get("regularization",0.),2),rec["lambda_in"],rec.get("scale"),rec["accepted"])


if __name__=="__main__":
    main()
