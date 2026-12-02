"""Change only the full-rank coordinate metric in an exact two-layer Maxwell problem."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logit

D = (.40,.55)
K = 2*np.pi
TRUTH = np.array([4.5,6.2])


def layer(epsilon, width):
    n=np.sqrt(epsilon)
    phase=K*width*n
    c,s=np.cos(phase),np.sin(phase)
    deriv=K*width/(2*n)
    M=np.empty(n.shape+(2,2),dtype=np.complex128)
    dM=np.empty_like(M)
    M[...,0,0]=M[...,1,1]=c
    M[...,0,1]=1j*s/n
    M[...,1,0]=1j*n*s
    dM[...,0,0]=dM[...,1,1]=-s*deriv
    dM[...,0,1]=1j*(c*deriv/n-s/(2*n**3))
    dM[...,1,0]=1j*(n*c*deriv+s/(2*n))
    return M,dM


def ratios(M):
    a,b,c,d=M[...,0,0],M[...,0,1],M[...,1,0],M[...,1,1]
    return np.stack((a+b-c-d, np.zeros_like(a), -a+b-c+d),axis=-1),(a+b+c+d)[...,None]


def ports(e):
    left,dl=layer(e[...,0],D[0])
    right,dr=layer(e[...,1],D[1])
    num,den=ratios(left@right)
    num[...,1]=2
    y=num/den
    dy=[]
    for derivative in (dl@right,left@dr):
        dp,dq=ratios(derivative)
        dy.append((dp-y*dq)/den)
    return y,np.stack(dy,axis=-1)


def problem(e):
    y,J=ports(e)
    error=y-OBS
    value=np.sum(abs(error)**2,axis=-1)/(2*OBS2)
    grad=np.sum((error[...,None].conj()*J).real,axis=-2)/OBS2
    return value,grad


def summarize(e):
    loss,g=problem(e)
    delta=1e-5
    axes=delta*np.eye(2)
    Hessian=np.stack([(problem(e+a)[1]-problem(e-a)[1])/(2*delta) for a in axes],axis=-1)
    eig=np.linalg.eigvalsh((Hessian+np.swapaxes(Hessian,-1,-2))/2.)
    return loss,g,eig


def flow(starts,rho,times,tol):
    M=np.array([[1.,rho],[rho,1.]])
    def rhs(t,z):
        u=expit(z.reshape(-1,2))
        e=1+7*u
        g=problem(e)[1]*(7*u*(1-u))
        return (-g@M).ravel()
    solution=solve_ivp(rhs,(0.,times[-1]),logit((starts-1)/7).ravel(),t_eval=times,
                       method="LSODA" if len(starts)==1 else "DOP853",atol=tol*.05,rtol=tol)
    if not solution.success:
        raise RuntimeError(solution.message)
    return 1+7*expit(solution.y.T.reshape(len(times),len(starts),2)),solution.nfev


OBS=ports(TRUTH)[0]
OBS2=float(np.vdot(OBS,OBS).real)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("layered_basins.json"))
    args=parser.parse_args()
    begin=perf_counter()
    axis=np.linspace(1.5,7.5,11)
    starts=np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    times=[300.,1200.,2400.]
    runs={}
    seeds=[]
    for rho in (0.,.65,-.65):
        snapshots,evals=flow(starts,rho,times,2e-8)
        final=snapshots[-1]
        loss,grad,curvature=summarize(final)
        rows=[]
        for i,e in enumerate(final):
            interior=(e.min()>1.001 and e.max()<7.999)
            small_grad=np.linalg.norm(grad[i])<2e-6
            positive_hessian=curvature[i,0]>1e-4
            truth_distance=np.linalg.norm(e-TRUTH)
            near_truth=truth_distance<.005
            far_truth=truth_distance>.35
            stable=interior and small_grad and positive_hessian
            rows.append(dict(initial=starts[i].tolist(),epsilon=e.tolist(),
                             relative_ports=float(np.sqrt(2*loss[i])),
                             physical_gradient=float(np.linalg.norm(grad[i])),
                             Hessian_eigenvalues=curvature[i].tolist(),
                             change_since_t300=float(np.linalg.norm(e-snapshots[-2,i])),
                             classification="target" if stable and near_truth else
                                            ("other_interior_min" if stable and far_truth else "undetermined")))
        runs[str(rho)]=dict(metric=[[1.,rho],[rho,1.]],rhs_evaluations=evals,rows=rows)
    for rho in (.65,-.65):
        for i,seed in enumerate(starts):
            plain=runs["0.0"]["rows"][i]["classification"]
            skew=runs[str(rho)]["rows"][i]["classification"]
            if {plain,skew}=={"target","other_interior_min"}:
                seeds.append(dict(index=i,epsilon=seed.tolist(),plain=plain,correlated=skew,rho=rho))
    witnesses=[]
    for metric in (.65,-.65):
        for direction in ("target","other_interior_min"):
            example=next((w for w in seeds if w["plain"]==direction and w["rho"]==metric),None)
            if not example:
                continue
            single=starts[example["index"]:example["index"]+1]
            extra={}
            for rho in (0.,metric):
                fine,_=flow(single,rho,[2400.,6000.,12000.],2e-10)
                loss,grad,H=summarize(fine[-1,0])
                predicted=runs[str(rho)]["rows"][example["index"]]
                extra[str(rho)]=dict(final=fine[-1,0].tolist(),
                                     rho=rho,relative_ports=float(np.sqrt(2*loss)),
                                     physical_gradient=float(np.linalg.norm(grad)),
                                     physical_Hessian_eigenvalues=H.tolist(),
                                     shift_from_first_integration=float(np.linalg.norm(
                                         fine[-1,0]-np.asarray(predicted["epsilon"]))),
                                     change_t6000_to_t12000=float(np.linalg.norm(fine[-1,0]-fine[-2,0])))
            witnesses.append(dict(**example,strict_replay=extra))
    check=np.array([2.7,4.4]);h=1e-6
    analytic=ports(check)[1]
    fd=np.stack([(ports(check+a)[0]-ports(check-a)[0])/(2*h) for a in h*np.eye(2)],axis=-1)
    y=ports(starts)[0]; power=np.abs(y[:,0])**2+np.abs(y[:,1])**2
    out=dict(geometry="Two lossless planar slabs with vacuum on both sides, lambda=1, "
                      "normal incidence, left/right reflection and reciprocal transmission once",
             thickness=list(D),truth=TRUTH.tolist(),observed=[[float(z.real),float(z.imag)] for z in OBS],
             data_relative_jacobian_check=float(np.linalg.norm(analytic-fd)/np.linalg.norm(fd)),
             max_left_energy_balance=float(np.max(np.abs(power-1))),times=times,runs=runs,
             switched_interior=seeds,opposing_switch_witnesses=witnesses,
             wall_seconds=perf_counter()-begin)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
