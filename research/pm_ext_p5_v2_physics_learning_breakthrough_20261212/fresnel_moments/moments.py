"""Seventh real-data replay. Augment round-six proposals only; preserve physical acceptance."""
from pathlib import Path
import argparse
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fresnel_trajectory"))
import trajectory as previous
from trajectory import replay,frozen,Implicit,clock,np
from polybox import project,rows,SETTINGS


class MomentPrior:
    def __init__(self,base):
        self.base=base
        self.A=rows(24)
        self.cache=None
        self.last={}

    def prox(self,z):
        t0=clock()
        v=self.base.prox(z)
        start=clock()
        y,dual,diag=project(z,v,self.A)
        dt=clock()-start
        self.cache=(z,z.copy(),v,y,dual)
        self.last=dict(self.base.last)
        self.last.update(round6_s=self.base.last["seconds"],projection_s=dt,
               moment_peak=float(y.max()),moment_mass=float(y.sum()),
               projection_distance=float(np.linalg.norm(y-v)),
               moment_displacement=float(np.linalg.norm(y-z)),
               **{"constraint_"+k:value for k,value in diag.items()})
        self.last["seconds"]=clock()-t0
        return y


def neural(n,upper,device):
    return MomentPrior(previous.neural(n,upper,device))


def fixed():
    return MomentPrior(previous.fixed())


class AuditedStage(frozen.TimedStage):
    """Capture unmodified physical update arrays, including before box and sparsification."""
    def direction(self,x,states,r,mu,log):
        update,mu=super().direction(x,states,r,mu,log)
        if update is None or self.prior is None:
            return update,mu
        def instrument(damping,attempt,event):
            self.prior.cache=None
            result=None
            try:
                result=update(damping,attempt,event)
                return result
            finally:
                if self.prior.cache is not None:
                    start=clock()
                    # The parent update adds the filtered correction in place to z.
                    work,z,v,y,dual=self.prior.cache
                    fields=dict(z=z,fraction=v,projected=y,dual=dual)
                    if result is not None:
                        fields.update(filtered=work,trial=result)
                    leaf=f"moment{log['step']:02d}_{attempt}.npz"
                    np.savez(self.out/leaf,**fields)
                    self.prior.cache=None
                    event.update(moment_file=leaf,moment_complete=result is not None,
                                 moment_save_s=clock()-start)
        return instrument,mu


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order",choices=["forward","reverse"],required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--online",type=Path,default=frozen.p.DEFAULT_ONLINE)
    args=p.parse_args()
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError("Use a fresh directory.")
    args.work.mkdir(parents=True,exist_ok=True)
    frozen.p.ImplicitPrior=neural
    frozen.Fixed=fixed
    frozen.TimedStage=AuditedStage
    if args.order=="reverse":
        frozen.ORDER.reverse()
    frozen.emit(args.work/"moments.json",dict(order=args.order,upper=previous.UPPER,prior=previous.PRIOR,
          n=24,seed=Implicit.seed,steps=Implicit.steps,layout=frozen.ORDER,kernel=list(previous.KERNEL),
          gradient_coefficient=previous.COEFF,**SETTINGS))
    sys.argv=[sys.argv[0],"--online",str(args.online),"--work",str(args.work)]
    frozen.main()
    replay.endpoints(args.work,args.online)


if __name__=="__main__":
    main()
