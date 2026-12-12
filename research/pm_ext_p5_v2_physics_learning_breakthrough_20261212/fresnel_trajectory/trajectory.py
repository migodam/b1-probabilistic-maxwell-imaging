"""A physics proposal supplies mass and a phase-amplitude estimate. Only geometry is learned."""
from pathlib import Path
import argparse
from math import sqrt
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fresnel_clock"))
import replay
from replay import frozen
from solver import np, torch, clock

Implicit=frozen.p.ImplicitPrior
KERNEL=(.125,.75,.125)
UPPER=7.
COEFF=.25
PRIOR="conservative_fraction"


def cell_average(v):
    """Exact cell averages of the tri-linear interpolant with zero exterior coefficients."""
    q=v
    for axis in range(3):
        q=frozen.convolve1d(q,KERNEL,axis=axis,mode="constant",cval=0.)
    return q


def mixture(z):
    m=float(np.sum(z))
    s=float(np.sum(z*z))
    g=sum(float(np.sum(np.diff(z,axis=j)**2)) for j in range(3))
    a=min(UPPER,(s+COEFF*g)/m) if m>0 else 0.
    return m,s,g,a


def constrained(r,z,m,a):
    """Project a fraction vector onto a box intersected with one affine hyperplane."""
    support=z>0.
    n=int(np.count_nonzero(support))
    y=np.zeros_like(z)
    if not n:return y,0.,0,0
    v=np.asarray(r[support],dtype=np.float64)
    volume=m/a
    assert 0.<volume<=n*(1+1.e-12)
    lo,hi=float(v.min()-1),float(v.max())
    for _ in range(60):
        t=.5*(lo+hi)
        if float(np.clip(v-t,0.,1.).sum())>volume:lo=t
        else:hi=t
    t=.5*(lo+hi)
    f=np.clip(v-t,0.,1.)
    y[support]=a*f
    assert abs(float(y.sum())-m)<=1.e-11*max(1.,m)
    return y,t,int(np.count_nonzero(f==1)),int(np.count_nonzero((f>0)&(f<1)))


def back(h,u,w):
    err=cell_average(h)-u
    return float(np.sum(w*err**2)),2*cell_average(w*err)


class Fraction:
    def __init__(self,net=None):
        self.net=net
        self.last={}

    @torch.inference_mode(False)
    @torch.enable_grad()
    def coordinates(self,u,w):
        net=self.net
        params=[v.clone().requires_grad_(True) for v in net.initial]
        first=[torch.zeros_like(v) for v in params]
        second=[torch.zeros_like(v) for v in params]
        for t in range(1,net.steps+1):
            h=net.forward(net.features,params)
            _,grad=back(h.detach().numpy().reshape(u.shape),u,w)
            g=torch.autograd.grad(h,params,grad_outputs=torch.from_numpy(grad.ravel()))
            lr=.009 if t<=40 else .003
            with torch.no_grad():
                for p,b,c,d in zip(params,first,second,g):
                    b.mul_(.9).add_(d,alpha=.1)
                    c.mul_(.99).addcmul_(d,d,value=.01)
                    p.addcdiv_(b,c.sqrt().add_(1.e-8),value=-lr*sqrt(1-.99**t)/(1-.9**t))
        with torch.no_grad():
            return net.forward(net.features,params).reshape(u.shape).numpy()

    def prox(self,z):
        tic=clock()
        assert z.shape==(24,24,24) and z.dtype==np.float64
        assert 0<=z.min() and z.max()<=UPPER
        m,s,g,a=mixture(z)
        u=np.clip(z/a,0.,1.).astype(np.float32) if a else np.zeros_like(z,dtype=np.float32)
        w=1+2*u
        w=w/w.sum()
        t0=clock()
        if self.net is not None:
            h=self.coordinates(u,w)
            info=dict(kind="coordinate_fraction",seed=self.net.seed,width=self.net.width,
                      parameters=self.net.nparams,steps=self.net.steps)
        else:
            h=cell_average(w*u)/cell_average(w)
            info=dict(kind="fixed_fraction",parameters=0,steps=0)
        raw=cell_average(h)
        inner=clock()-t0
        assert np.isfinite(raw).all()
        y,theta,nfull,nedge=constrained(raw,z,m,a)
        displacement=float(np.linalg.norm(y-z))
        self.last=dict(**info,device="cpu",coordinate=PRIOR,upper=UPPER,inner_seconds=inner,
             mass=m,second=s,gradient2=g,amplitude=a,prior_mass=float(np.sum(y)),
             candidate_support=int(np.count_nonzero(z)),prior_full=nfull,prior_edge=nedge,
             threshold=theta,chi_candidate_peak=float(z.max()),chi_prior_peak=float(y.max()),
             fit_weighted_mse=float(np.sum(w*(raw-u)**2)),
             displacement=displacement,relative_displacement=displacement/max(sqrt(s),1.e-30))
        self.last["seconds"]=clock()-tic
        return y


def neural(n,upper,device):
    assert n==24 and upper==7. and device=="cpu"
    net=Implicit(n=n,upper=upper,device=device)
    assert net.nparams==3745 and net.seed==5121264 and net.steps==64
    return Fraction(net)


def fixed():
    return Fraction()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order",choices=["forward","reverse"],required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--online",type=Path,default=frozen.p.DEFAULT_ONLINE)
    args=p.parse_args()
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError("A fresh directory is required")
    args.work.mkdir(parents=True,exist_ok=True)
    frozen.p.ImplicitPrior=neural
    frozen.Fixed=fixed
    if args.order=="reverse":
        frozen.ORDER.reverse()
    frozen.emit(args.work/"trajectory.json",dict(order=args.order,upper=UPPER,prior=PRIOR,
          n=24,seed=Implicit.seed,steps=Implicit.steps,layout=frozen.ORDER,kernel=list(KERNEL),
          gradient_coefficient=COEFF))
    sys.argv=[sys.argv[0],"--online",str(args.online),"--work",str(args.work)]
    frozen.main()
    replay.endpoints(args.work,args.online)


if __name__=="__main__":
    main()
