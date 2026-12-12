"""Eight independent 210 s endpoints, then every accepted-state high-band TP prediction."""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fresnel_trajectory"))
import trajectory as original
from trajectory import frozen,Implicit,clock,np
from coherent import SETTINGS,gram,evaluate
from post import endpoints

ARMS=("C","B","N","D")


class WavePrior:
    def __init__(self,base,norm):
        self.base=base
        self.norm=norm
        self.last={}
        self.fields={}
        self.working=None

    def attach(self,eng):
        physical=eng.fields
        def record(x,w,state):
            tx,rx,err=physical(x,w,state)
            self.working=w
            self.fields[eng.f]=(eng,tx,rx)
            return tx,rx,err
        eng.fields=record

    def prox(self,z):
        start=clock()
        assert len(self.fields)==13
        ids,G,info=gram(z,self.working,self.fields,self.norm)
        history=[]
        canonical=original.back
        def loss(h,u,w):
            err=original.cell_average(h)-u
            value,g=evaluate(err,w,ids,G)
            history.append(value)
            local=2*original.cell_average(w*err)
            if info["active"]:
                extra=np.zeros_like(z)
                extra.ravel()[ids]=2.*g
                local+=original.cell_average(extra).astype(local.dtype)
            return value["total"],local
        # Scoped to this one single-threaded fit, restoring the exact original function.
        raw_fit={}
        coordinates=self.base.coordinates
        def evaluate_final(u,w):
            h=coordinates(u,w)
            raw_fit.update(evaluate(original.cell_average(h)-u,w,ids,G)[0])
            return h
        self.base.coordinates=evaluate_final
        original.back=loss
        try:
            v=self.base.prox(z)
        finally:
            original.back=canonical
            self.base.coordinates=coordinates
        assert len(history)==64
        A=self.base.last["amplitude"]
        u=np.clip(z/A,0.,1.).astype(np.float32) if A else np.zeros_like(z,dtype=np.float32)
        w=1+2*u
        w=w/w.sum()
        final=evaluate(v/A-u if A else v-u,w,ids,G)[0]
        delta=(v-z).ravel()[ids]
        info.update(steps=history,after_adam=raw_fit,after_mass=final,proposal_pp_squared=float(delta@(G@delta))*info["trace"],
                    image_trace=float(w.sum(dtype=np.float64)),fraction_s=self.base.last["seconds"])
        self.last=self.base.last.copy()
        self.last.update(metric=info,seconds=clock()-start)
        return v


class Stage(frozen.TimedStage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.arm=="B":
            self.prior=WavePrior(self.prior,self.norm)
            for eng in self.by.values():self.prior.attach(eng)
        elif self.arm=="N":
            assert self.prior is None
            self.prior=original.neural(24,7.,"cpu")

    def direction(self,x,states,r,mu,log):
        if self.arm=="B":self.prior.fields.clear()
        return super().direction(x,states,r,mu,log)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order",choices=["forward","reverse"],required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--online",type=Path,required=True)
    args=p.parse_args()
    if args.work.exists() and any(args.work.iterdir()):raise FileExistsError(args.work)
    args.work.mkdir(parents=True,exist_ok=True)
    frozen.ARMS=ARMS
    frozen.ORDER[:]=[(t,a) for t,arms in zip(frozen.TARGETS,(ARMS,ARMS[::-1])) for a in arms]
    if args.order=="reverse":frozen.ORDER.reverse()
    frozen.p.ImplicitPrior=original.neural
    frozen.Fixed=original.fixed
    frozen.TimedStage=Stage
    frozen.emit(args.work/"transfer.json",dict(order=args.order,upper=original.UPPER,prior=original.PRIOR,
          n=24,seed=Implicit.seed,steps=Implicit.steps,layout=frozen.ORDER,kernel=list(original.KERNEL),
          gradient_coefficient=original.COEFF,**SETTINGS))
    sys.argv=[sys.argv[0],"--online",str(args.online),"--work",str(args.work)]
    frozen.main()
    endpoints(args.work,args.online)


if __name__=="__main__":main()
