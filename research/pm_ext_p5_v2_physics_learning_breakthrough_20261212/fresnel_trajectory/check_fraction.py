"""Independent algebraic and differentiation checks. Never load any target, solver state or PP/TP."""
from itertools import product
import argparse
from pathlib import Path
import json
from trajectory import np, torch, Implicit, Fraction, mixture, cell_average, constrained, back


def cube_quad(values):
    # Two Gauss points in each half cell, accumulating tensor-product nodal weights.
    q=np.array([.25*(1.-1./np.sqrt(3.)),.25*(1.+1./np.sqrt(3.))])
    points=np.r_[-q,q]
    out=np.zeros_like(values)
    padded=np.pad(values,1)
    size=len(values)
    for key in product([-1,0,1],repeat=3):
        weight=np.prod([np.maximum(1.-abs(points-i),0.).mean() for i in key])
        out+=weight*padded[tuple(slice(i+1,i+1+size) for i in key)]
    return out


def main():
    torch.set_num_threads(1)
    rng=np.random.default_rng(913123)
    cube=rng.standard_normal((6,6,6))
    direction=rng.standard_normal(cube.shape)
    u=rng.random(cube.shape)
    w=1+2*u
    w=w/w.sum()
    h=1.e-5
    direct=cube_quad(cube)
    loss,grad=back(cube,u,w)
    diff=(back(cube+h*direction,u,w)[0]-back(cube-h*direction,u,w)[0])/(2*h)
    analytic=np.vdot(direction,grad)
    network=Implicit(6,7.)
    p=[t.clone().to(torch.float64).requires_grad_(True) for t in network.initial]
    tangent=[torch.randn(t.shape,generator=torch.Generator().manual_seed(338+j),
                         dtype=torch.float64) for j,t in enumerate(p)]
    feats=network.features.to(torch.float64)
    output=network.forward(feats,p)
    adj=back(output.detach().numpy().reshape(cube.shape),u,w)[1]
    grads=torch.autograd.grad(output,p,grad_outputs=torch.as_tensor(adj.ravel()))
    net_derivative=sum(float((dz*v).sum()) for dz,v in zip(grads,tangent))
    def obj(delta):
        trials=[(a+delta*b).detach() for a,b in zip(p,tangent)]
        pred=network.forward(feats,trials).numpy().reshape(cube.shape)
        return np.sum(w*(cube_quad(pred)-u)**2)
    eps=1.e-6
    net_fd=(obj(eps)-obj(-eps))/(2*eps)
    fitted=Fraction(network).coordinates(u.astype(np.float32),w.astype(np.float32))
    assert fitted.shape==u.shape and np.isfinite(fitted).all()

    errors=[]
    for _ in range(32):
        z=7.*rng.random(cube.shape)**4
        z[z<.2]=0.
        m,s,g,a=mixture(z)
        raw=rng.normal(size=z.shape)
        y,shift,_,_=constrained(raw,z,m,a)
        active=z>0
        assert np.all(y[~active]==0.) and y.max()<=a and y.min()>=0.
        mass=abs(y.sum()-m)/m
        station=abs(y[active]/a-np.clip(raw[active]-shift,0,1)).max()
        f=y[active]/a
        # Feasible perturbations move one probability from i to j.
        v=raw[active]-f
        kkt=max(0.,float(v[f<1-1.e-12].max()-v[f>1.e-12].min()))
        errors.append([mass,station,kkt])
    flat=np.full((4,4,4),2.25)
    m,s,g,a=mixture(flat)
    assert g==0 and a==2.25 and np.allclose(constrained(np.zeros_like(flat),flat,m,a)[0],flat)
    # The derivative on a fixed free set is an orthogonal centering projector.
    m0,s0,g0,a0=mixture(u)
    y0,t0,_,_=constrained(cube,u,m0,a0)
    free=(y0>0)&(y0<a0)
    da=np.zeros_like(cube)
    da[free]=a0*(direction[free]-direction[free].mean())
    numerical=(constrained(cube+h*direction,u,m0,a0)[0]-constrained(cube-h*direction,u,m0,a0)[0])/(2*h)

    q=np.array([.5-.5/np.sqrt(3.),.5+.5/np.sqrt(3.)])
    loss2=q*(1-q)
    grad2=(1-q)**2+q**2
    coeff=float(loss2.mean()/grad2.mean())
    # 4-cube alternating grid levels. For pure cells no second moment is missing.
    checker=(np.indices((4,4,4)).sum(axis=0)%2).astype(float)
    bias=mixture(checker)[3]-1.
    r=dict(integral_max_abs=float(abs(direct-cell_average(cube)).max()),
           K_pullback_error=float(abs(np.vdot(cube,cell_average(direction))-np.vdot(cell_average(cube),direction))),
           loss_derivative_abs=float(abs(diff-analytic)),
           network_derivative_abs=float(abs(net_fd-net_derivative)),
           mass_max_relative=float(np.max(errors,axis=0)[0]),projection_KKT_max=float(np.max(errors,axis=0)[2]),
           projection_derivative_abs=float(abs(da-numerical).max()),planar_coefficient=coeff,
           checkerboard_amplitude_bias=bias,numeric_seed=913123)
    assert max(v for k,v in r.items() if k.endswith(("_abs","error","_relative","_max")))<1.e-7
    assert abs(coeff-.25)<1.e-14 and abs(bias-1.125)<1.e-14
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"fraction_check.json")
    result=main()
    print(result)
    p.parse_args().out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
