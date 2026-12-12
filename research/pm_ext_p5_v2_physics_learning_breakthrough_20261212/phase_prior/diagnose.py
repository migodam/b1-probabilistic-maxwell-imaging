"""Material directions only, on three analytic development phantoms and val/0000...0009."""
from time import perf_counter, process_time, sleep
from pathlib import Path
from itertools import permutations, product
import argparse, csv, json, platform, importlib.util
import numpy as np
if __package__:
    from .guide import make
else:
    from guide import make

HERE=Path(__file__).resolve().parent
J=HERE.parents[2]/".artifacts"/HERE.parent.name
N=24
LIMIT=5.5
KINDS=("single","linear","learned")
MODES=("clean","repeat","fine_noise","seed","seed_noise")
PHASES=tuple(product([0,1],repeat=3))


class Clock:
    """Throttle the whole run. One operation is timed before any governor sleep."""
    def __init__(self,duty=.19):
        self.t=perf_counter()
        self.c=process_time()
        self.wait=0.
        self.duty=duty

    def pace(self):
        delay=(process_time()-self.c)/self.duty-(perf_counter()-self.t)
        if delay>0.:
            start=perf_counter()
            sleep(delay)
            self.wait+=perf_counter()-start

    def report(self):
        self.pace()
        elapsed=perf_counter()-self.t
        cpu=process_time()-self.c
        return dict(total_s=elapsed,cpu_s=cpu,wait_s=self.wait,cores=cpu/elapsed,duty=self.duty)


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mean2(u):
    a,b,c=(i//2 for i in u.shape)
    return u.reshape(a,2,b,2,c,2).mean(axis=(1,3,5))


def tile(x):
    return x.repeat(2,axis=0).repeat(2,axis=1).repeat(2,axis=2)


def analytic():
    # Three completely separate fields defined in grid units. No wave generator.
    coords=np.indices((N,)*3,dtype=float)+.5
    x,y,z=coords
    phase=.62*(z-11.5)
    r2=(x-11.3-4.8*np.cos(phase))**2+(y-12.6-4.8*np.sin(phase))**2
    tube=(r2<=1.35**2)&(z>=3)&(z<=21)
    wedge=((.7*x+.42*y+.2*z<11.8)&(z-.22*x<10)&(y+.26*x<19)&(z>1.3))
    stripe=((x.astype(int)+y.astype(int)+z.astype(int))%2==0)&np.logical_and.reduce(
        [((p>=6)&(p<18)) for p in coords])
    yield "tube",tube*(2.7+.6*np.cos(phase))
    yield "wedge",wedge*(3.7+.037*y)
    yield "parity",stripe*4.


def fields(root):
    for name,v in analytic():
        yield "analytic",name,name,v
    for i in range(10):
        with np.load(root/"data/val"/f"{i:04d}.npz",allow_pickle=False) as f:
            assert int(f["seed"])==250622000+i
            v=f["x24"].astype(np.float64).reshape((N,)*3)
            assert 0<=v.min()<=v.max()<=LIMIT+1.e-12
            yield "val",f"{i:04d}",str(f["family"]),v.clip(0,LIMIT)


def inputs(v,index,single):
    rng=np.random.default_rng(13012000+index)
    coarse=mean2(v)
    copied=tile(coarse)
    yield MODES[0],v
    yield MODES[1],copied
    extent=np.lib.stride_tricks.sliding_window_view(np.pad(v>0,1),(3,)*3)
    active=np.any(extent,axis=(3,4,5))
    yield MODES[2],np.clip(v+.08*v.max()*rng.standard_normal(v.shape)*active,0,LIMIT)
    yield MODES[3],single(copied)
    noisy=coarse+.05*v.max()*rng.standard_normal(coarse.shape)*(coarse>0)
    yield MODES[4],single(tile(noisy.clip(0,LIMIT)))


def mag(u):return float(np.linalg.norm(u.ravel()))


def maxabs(u):return float(np.max(abs(u)))


def iou(u,v):
    a,b=u>=.30,v>=.30
    return float(np.sum(a&b)/max(1,np.sum(a|b)))


def evaluate(v,u,y):
    base=mag(v)
    d=y-u
    current=u-v
    after=y-v
    err=mag(current)/base
    final=mag(after)/base
    move=mag(d)/base
    coarse=mag(tile(mean2(current)))/base
    coarse_out=mag(tile(mean2(after)))/base
    detail=mag(current-tile(mean2(current)))/base
    detail_out=mag(after-tile(mean2(after)))/base
    assert max(abs(coarse**2+detail**2-err**2),abs(coarse_out**2+detail_out**2-final**2))<1.e-12
    work=float(np.vdot(d,-current).real/base**2)
    cross=move**2-2*work
    assert abs(final**2-err**2-cross)<1.e-12
    signed=work/(err*move) if min(err,move)>1.e-12 else None
    mass=abs(float(y.sum()-u.sum()))/max(1.,float(u.sum()))
    assert mass<2.e-13 and 0<=y.min()<=y.max()<=LIMIT
    delta=mag(tile(mean2(d)))/base
    return dict(l2_before=err,l2_after=final,gain=err-final,iou_before=iou(u,v),
                iou_after=iou(y,v),coarse_before=coarse,coarse_after=coarse_out,
                detail_before=detail,detail_after=detail_out,mean_motion=delta,move=move,
                work=work,cosine=signed,delta_squared=cross,mass_gap=mass,peak=float(y.max()))


def independent(root,u,kind,clock):
    # Explicitly construct each complete subdomain and run the original SciPy lift.
    source=HERE.parent/"cell/neural.py"
    spec=importlib.util.spec_from_file_location("frozen_cell",source)
    nn=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nn)
    op=nn.load(root/"cell/model.npz",linear=kind=="linear")
    phases=PHASES[:1] if kind=="single" else PHASES
    out=[]
    for s in phases:
        sub=tuple(slice(k,N-k) for k in s)
        mean=mean2(u[sub])
        full=np.pad(mean,[(0,k) for k in s],mode="edge")
        trial=u.copy()
        y=op(full.ravel()).material
        trial[sub]=y[tuple(slice(0,N-2*k) for k in s)]
        out.append(trial)
        clock.pace()
    return np.mean(out,axis=0)


def checks(ops,root,clock,out):
    rng=np.random.default_rng(13122100)
    u=np.zeros((N,)*3)
    # Corner, edge, both box endpoints and asymmetric interior. No case files.
    u[:6,:8,:10]=rng.uniform(0.,LIMIT,size=(6,8,10))
    u[-4:,-5:,:9]=rng.choice([0.,LIMIT],size=(4,5,9))
    u[8:14,11:16,8:15]=rng.uniform(.2,LIMIT,size=(6,5,7))
    group=[]
    measurements=[]
    for name,f in ops.items():
        base=f(u)
        ref=independent(root,u,name,clock)
        gap=maxabs(ref-base)
        assert gap<1.e-11
        for perm in permutations(range(3)):
            for signs in product((-1,1),repeat=3):
                def move(x):return x.transpose(perm)[tuple(slice(None,None,i) for i in signs)]
                y=f(move(u))
                residual=maxabs(y-move(base))
                assert residual<1.e-11
                group.append(dict(method=name,axes="".join(map(str,perm)),sign="".join(
                    "+" if z>0 else "-" for z in signs),sup_gap=residual))
                clock.pace()
        # Shift one cell, zero on the incoming face. Compare only unaffected interiors.
        crop=(slice(3,21),)*3
        errors=[]
        possible=[]
        for axis in range(3):
            def shift(x):
                y=np.zeros_like(x)
                y.swapaxes(0,axis)[1:]=x.swapaxes(0,axis)[:-1]
                return y
            interior=list(crop)
            interior[axis]=slice(4,21)
            diff=f(shift(u))-shift(base)
            errors.append(maxabs(diff[tuple(interior)]))
            possible.append(maxabs(diff))
            clock.pace()
        if name!="single":assert max(errors)<1.e-11
        corner=np.zeros_like(u)
        corner[0,0,0]=3.
        response=f(corner)
        assert maxabs(response[2:])==maxabs(response[:,2:])==maxabs(response[:,:,2:])==0
        flat=f(u.reshape(-1))
        assert flat.shape==(N**3,) and flat.dtype==np.float64 and np.array_equal(flat,base.ravel())
        assert np.array_equal(f(u.reshape(72,192)),base.reshape(72,192))
        constant=max(maxabs(f(np.full_like(u,x))-x) for x in (0.,2.3,LIMIT))
        assert constant<1.e-11
        item=dict(method=name,reference_max=gap,group_max=max(q["sup_gap"] for q in group if q["method"]==name),
                  translation_interior_max=max(errors),translation_all_max=max(possible),
                  constant_max=constant,corner_mass=float(response.sum()),
                  corner_retained=float(response[0,0,0]),corner_far_max=maxabs(response[-4:]),
                  example_mass=abs(float(base.sum()-u.sum()))/u.sum(),
                  largest_change_block_mean=maxabs(mean2(base-u)))
        measurements.append(item)
        clock.pace()
    write(out/"symmetry.csv",group)
    write(out/"checks.csv",measurements)
    return measurements


def summary(rows):
    agg=[]
    for group in ("val","analytic"):
        for mode in MODES:
            batch=[q for q in rows if q["mode"]==mode and q["group"]==group]
            grouped={k:[r for r in batch if r["method"]==k] for k in KINDS}
            def series(method,key):return np.asarray([r[key] for r in grouped[method]])
            for k in KINDS:
                selected=grouped[k]
                keys=("l2_before","l2_after","iou_before","iou_after","coarse_before","coarse_after",
                      "detail_before","detail_after","gain","mean_motion","work","move")
                val={key:float(series(k,key).mean()) for key in keys}
                cos=[i["cosine"] for i in selected if i["cosine"] is not None]
                agg.append(dict(group=group,mode=mode,method=k,count=len(selected),**val,
                     cosine_n=len(cos),cosine_avg=float(np.mean(cos)) if cos else None,
                     descent=sum(x>1.e-11 for x in cos),improved=int(np.sum(series(k,"gain")>1.e-11)),
                     worse=int(np.sum(series(k,"gain")< -1.e-11)),
                     beats_linear=int(np.sum(series(k,"l2_after")+1.e-11<series("linear","l2_after"))),
                     beats_single=int(np.sum(series(k,"l2_after")+1.e-11<series("single","l2_after"))),
                     iou_improved=int(np.sum(series(k,"iou_after")>series(k,"iou_before")+1.e-11))))
    return agg


def run(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    clk=Clock()
    load=perf_counter()
    ops={k:make(args.root/"cell/model.npz",k) for k in KINDS}
    setup_s=perf_counter()-load
    clk.pace()
    checked=checks(ops,args.root,clk,out)
    print("reference and symmetry",checked,flush=True)
    costs=[]
    rows=[]
    for i,(group,num,family,v) in enumerate(fields(args.root)):
        for mode,u in inputs(v,i,ops["single"]):
            for name,op in ops.items():
                tick,cpu=perf_counter(),process_time()
                y=op(u)
                elapsed,used=perf_counter()-tick,process_time()-cpu
                tag=dict(group=group,index=num,family=family,mode=mode,method=name)
                costs.append(dict(**tag,wall_s=elapsed,cpu_s=used))
                metric=evaluate(v,u,y)
                if name=="single":assert metric["mean_motion"]<1.e-11
                rows.append(dict(**tag,**metric))
                clk.pace()
        print("material",num,family,flush=True)
    rng=np.random.default_rng(12129551)
    for index in range(3):
        dense=rng.uniform(0,LIMIT,(N,)*3)
        for name,f in ops.items():
            t,c=perf_counter(),process_time()
            z=f(dense)
            elapsed,used=perf_counter()-t,process_time()-c
            assert 0.<=z.min()<=z.max()<=LIMIT and abs(dense.sum()-z.sum())/dense.sum()<1.e-13
            costs.append(dict(group="timing",index=str(index),family="dense",mode="dense",method=name,
                              wall_s=elapsed,cpu_s=used))
            clk.pace()
    write(out/"directions.csv",rows)
    write(out/"summary.csv",summary(rows))
    write(out/"timing.csv",costs)
    report=dict(program="diagnose.py",platform=platform.platform(),processor=platform.processor(),
                python=platform.python_version(),numpy=np.__version__,setup_three_s=setup_s,
                rows=len(rows),max_mass_relative=max(v["mass_gap"] for v in rows),
                clock=clk.report())
    for group in ["val","timing"]:
        for method in KINDS:
            ts=np.array([v["wall_s"] for v in costs if v["method"]==method and v["group"]==group])
            report[group+"_"+method]=dict(n=len(ts),mean_s=ts.mean(),median_s=np.median(ts),
                                         p95_s=np.percentile(ts,95),max_s=ts.max())
    (out/"clock.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("completed",report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=J)
    parser.add_argument("--out",type=Path,default=HERE)
    run(parser.parse_args())
