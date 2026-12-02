"""Independent dense KKT references for the implemented projector operations."""
from collections import Counter
from time import perf_counter, process_time
from types import SimpleNamespace
import json

import numpy as np
from scipy.optimize import brentq

from cayley import Background, PortBall, material_for, multiplier
from exact import Ports, dense_block, norm2
from prepare import HERE

rng = np.random.default_rng(20261202)
gamma = .5


def c(shape):
    return rng.normal(size=shape)+1j*rng.normal(size=shape)


def main():
    wall, cpu = perf_counter(), process_time()
    shape = (4,4)
    x = np.arange(-3,4)
    dx,dy = np.meshgrid(x,x)
    kernel = np.zeros((8,8), complex)
    kernel[np.ix_(x%8,x%8)] = .14j*np.exp(-.28*(dx**2+dy**2))
    nt,nr = 3,5
    mask = np.asarray([[True,False,True],[False,True,True],[True,True,True],
                       [True,True,False],[False,True,True]])
    m0 = rng.uniform(0,5,16)
    port = Ports(dict(B=c((16,nt)), S=c((nr,16)), Y=np.where(mask,c((nr,nt)),0),
                      shape=shape, mask=mask, delta=np.asarray(.3), upper=np.asarray(5.),
                      loss=np.asarray(.19), kernel0=kernel))
    w,v = c((16,nt)), c((16,nt))
    clock = SimpleNamespace(counts=Counter(),check=lambda:None)
    op = Background(port,gamma,clock)
    ball = PortBall(op,clock)
    minus,plus = ball.project(w,v)
    solution=(minus-plus)/(2j*gamma)
    g = dense_block(kernel,shape,np.arange(16))
    p,q = (g+1j*gamma*np.eye(16),g-1j*gamma*np.eye(16))
    h = p.conj().T@p+q.conj().T@q
    rhs = p.conj().T@(w-port.B)+q.conj().T@(v-port.B)

    def reference(eta):
        currents, errs = [], []
        for i, keep in enumerate(mask.T):
            s,y = port.S[keep],port.Y[keep,i]
            out = np.linalg.solve(h+eta*(s.conj().T@s),rhs[:,i]+eta*(s.conj().T@y))
            currents.append(out)
            errs.append(norm2(s@out-y))
        return np.column_stack(currents),sum(errs)

    eta = brentq(lambda x:reference(x)[1]-port.delta**2,0,1e7,xtol=1e-13)
    expected = reference(eta)[0]
    ball.radius = 0.
    u,vv = ball.project(w,v)
    equality_residual = np.sqrt(norm2(port.receive((u-vv)/(2j*gamma))-port.Y))
    raw_cost=norm2(minus-w)+norm2(plus-v)
    expected_cost=norm2(p@expected+port.B-w)+norm2(q@expected+port.B-v)

    mass_checks=[]
    mesh=np.linspace(0,5,40001)
    waves=[(w,v),(c((16,nt)),c((16,nt)))]
    z=port.z
    for graph in (False,True):
        actual=material_for(waves,[port,port],gamma,graph_metric=graph)
        s=(1+1j*gamma*z*mesh)/(1-1j*gamma*z*mesh)
        grid_margins=[]
        for i,aa in enumerate(actual):
            truth_curve=sum(np.sum(abs(a[i]-s[:,None]*b[i])**2,axis=1) for a,b in waves)
            exact_value=sum(norm2(a[i]-multiplier(np.array([aa]),port,gamma)[0,0]*b[i])
                            for a,b in waves)
            if graph:
                truth_curve /= 1+abs(s)**2
                exact_value /= 1+abs(multiplier(np.array([aa]),port,gamma)[0,0])**2
            grid_margins.append(exact_value-float(truth_curve.min()))
        mass_checks.append(dict(graph_metric=graph,largest_cost_excess=max(grid_margins)))
    fwd = port.forward(m0,tangent=True)
    delta = rng.normal(size=16)
    eps = 1e-6
    explicit = port.receive(port.forward(m0+eps*delta)[0] - port.forward(m0-eps*delta)[0])/(2*eps)
    exact = np.where(mask,fwd[2]@(port.z*fwd[1]*delta[:,None]),0)
    report=dict(case="fixed small direct KKT and compact sampled arc controls",
                independent_ball_current_relative=float(np.linalg.norm(solution-expected)/np.linalg.norm(expected)),
                ball_active_residual_error=float(abs(np.sqrt(norm2(port.receive(solution)-port.Y))-port.delta)),
                ball_projection_cost_error=float(abs(raw_cost-expected_cost)),
                equality_projection_residual=float(equality_residual),
                material_arc=mass_checks,linearization_relative=float(np.linalg.norm(exact-explicit)/np.linalg.norm(exact)),
                elapsed_wall_s=perf_counter()-wall,elapsed_cpu_s=process_time()-cpu)
    (HERE/"projector_checks.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
