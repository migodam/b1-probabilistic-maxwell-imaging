"""Apply only the frozen priors in static local-field coordinates; leave Maxwell and LM unchanged."""
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fresnel_clock"))
import replay
from replay import frozen
from solver import np, torch, clock

Implicit = frozen.p.ImplicitPrior
UPPER = 7./(1.+7./3.)


def polar(x):
    return x/(1.+x/3.)


def contrast(p):
    return p/(1.-p/3.)


class LocalSmooth:
    """One locally constant weighted fit. Reuse the same gain, mass clamp and edge blend as B."""
    def __init__(self):
        self.last={}

    @staticmethod
    def blur(z):
        out=z
        for axis in range(3):
            out=frozen.convolve1d(out,[.25,.5,.25],axis=axis,mode="nearest")
        return out

    @torch.no_grad()
    def prox(self,x):
        start=clock()
        z=torch.as_tensor(x,dtype=torch.float32).clone().flatten().clamp(0.,UPPER)
        scale=z.amax().clamp_min(.05)
        u=z/scale
        w=1+2*u
        w=(w/w.sum()).reshape(x.shape).numpy()
        pred=self.blur(w*z.reshape(x.shape).numpy())/self.blur(w)
        fitted=torch.from_numpy(pred).flatten().clamp(0.,UPPER)
        fitted=(fitted*(z.sum()/fitted.sum().clamp_min(1e-12)).clamp(.5,2.)).clamp(0.,UPPER)
        cube=u.reshape(x.shape)
        edge=torch.zeros_like(cube)
        for i in range(3):
            d=cube.diff(dim=i).square()
            edge.narrow(i,0,cube.size(i)-1).add_(d)
            edge.narrow(i,1,cube.size(i)-1).add_(d)
        mix=.12+.48/(1+edge.flatten()/(6*.15**2))
        y=(z+mix*(fitted-z)).clamp(0.,UPPER)
        if not torch.isfinite(y).all():
            raise ArithmeticError("non-finite weighted local estimate")
        self.last=dict(steps=0,parameters=0,kind="fixed_binomial",device="cpu",
                       displacement=float(torch.linalg.vector_norm(y-z)),
                       relative_displacement=float(torch.linalg.vector_norm(y-z)/
                                                   torch.linalg.vector_norm(z).clamp_min(1e-12)),
                       blend_mean=float(mix.mean()))
        out=y.reshape(x.shape).numpy().astype(x.dtype)
        self.last["seconds"]=clock()-start
        return out


class LocalField:
    """Every proposal is unwarped before pair.Stage sees a contrast correction."""
    def __init__(self, inner):
        self.inner=inner
        self.last={}

    def prox(self,z):
        tic=clock()
        assert z.shape==(24,24,24) and z.dtype==np.float64
        assert np.min(z)>=0 and np.max(z)<=7.
        p=polar(z)
        rho=self.inner.prox(p)
        # The inner FP32 coordinate cap is rounded. Reapply that box in FP64.
        rho=np.clip(rho,0.,UPPER)
        proposal=np.clip(contrast(rho),0.,7.)
        assert np.all(np.isfinite(proposal))
        self.last=dict(self.inner.last)
        self.last.update(coordinate="static_local_field",upper=UPPER,
            inner_seconds=self.last["seconds"],chi_candidate_peak=float(z.max()),
            p_candidate_peak=float(p.max()),p_prior_peak=float(rho.max()),
            chi_prior_peak=float(proposal.max()),
            chi_displacement=float(np.linalg.norm(proposal-z)))
        self.last["seconds"]=clock()-tic
        return proposal


def neural(n,upper,device):
    assert n==24 and upper==7. and device=="cpu"
    obj=Implicit(n=n,upper=UPPER,device=device)
    assert obj.steps==64 and obj.seed==5121264 and obj.nparams==3745
    return LocalField(obj)


def fixed():
    return LocalField(LocalSmooth())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order",choices=["forward","reverse"],required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--online",type=Path,default=frozen.p.DEFAULT_ONLINE)
    args=parser.parse_args()
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError("Use a fresh dedicated output directory.")
    args.work.mkdir(parents=True,exist_ok=True)
    frozen.p.ImplicitPrior=neural
    frozen.Fixed=fixed
    if args.order=="reverse":
        frozen.ORDER.reverse()
    frozen.emit(args.work/"localfield.json",dict(order=args.order,upper=UPPER,prior="p=chi/(1+chi/3)",
        n=24,seed=Implicit.seed,steps=Implicit.steps,layout=frozen.ORDER))
    sys.argv=[sys.argv[0],"--online",str(args.online),"--work",str(args.work)]
    frozen.main()
    replay.endpoints(args.work,args.online)


if __name__=="__main__":
    main()
