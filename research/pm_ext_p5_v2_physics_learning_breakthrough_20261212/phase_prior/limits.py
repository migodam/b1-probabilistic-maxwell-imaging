"""Algebraic counterexamples and small-amplitude limit; independent of any data set."""
import argparse, json
from pathlib import Path
if __package__:
    from .diagnose import Clock, write, np, make, HERE, J, PHASES, KINDS, N, maxabs, tile, mean2
else:
    from diagnose import Clock, write, np, make, HERE, J, PHASES, KINDS, N, maxabs, tile, mean2


def average(u,single):
    phases=PHASES[:1] if single else PHASES
    y=np.zeros_like(u,dtype=float)
    for phase in phases:
        sel=tuple(slice(k,N-k) for k in phase)
        q=u.copy()
        q[sel]=tile(mean2(u[sel]))
        y+=q/len(phases)
    return y


def evaluate(root,out):
    clock=Clock()
    out.mkdir(exist_ok=True,parents=True)
    shape=(N,N,N)
    coords=np.indices(shape)
    parity=(-1.)**coords.sum(axis=0)
    odd=2.25+1.5*parity
    even=2.25-1.5*parity
    valid=np.prod(1+((coords>0)&(coords<N-1)).astype(int),axis=0)
    h=np.zeros(shape)
    h[7:10,9:14,10:15]=np.random.default_rng(10502091).uniform(.1,.95,(3,5,5))
    h[:4,:5,:4]=np.random.default_rng(10502092).uniform(.2,.9,(4,5,4))
    # Infinite-lattice derivative in the interior of the finite grid.
    true=h.copy()
    for axis in range(3):
        x=true.swapaxes(axis,0)
        x[1:-1]=.25*x[:-2]+.5*x[1:-1]+.25*x[2:]
    rows=[]
    for k in KINDS:
        f=make(root/"cell/model.npz",k)
        a=f(odd)
        clock.pace()
        b=f(even)
        clock.pace()
        weight=0. if k=="single" else (8-valid)/8.
        mismatch=max(maxabs(a-(2.25+1.5*weight*parity)),maxabs(b-(2.25-1.5*weight*parity)))
        assert mismatch<1.e-11
        common=maxabs((a-b)[1:-1,1:-1,1:-1])
        assert common<1.e-11
        limit=average(h,k=="single")
        convolution=maxabs((limit-true)[1:-1,1:-1,1:-1])
        if k!="single":assert convolution<1.e-13
        for t in [1.e-3,1.e-4,1.e-5,1.e-6,1.e-7]:
            actual=f(t*h)/t
            gap=maxabs(actual-limit)
            rows.append(dict(method=k,checkerboard_full=mismatch,opposite_interior=common,
                             inner_convolution=convolution,epsilon=t,directional_error=gap))
            clock.pace()
        assert rows[-1]["directional_error"]<1.e-5
    write(out/"limits.csv",rows)
    report=clock.report()
    (out/"limits_clock.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=J)
    p.add_argument("--out",type=Path,default=HERE)
    a=p.parse_args()
    evaluate(a.root,a.out)
