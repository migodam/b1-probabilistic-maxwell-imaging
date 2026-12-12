"""Compare support-compressed solver against existing independent development sample 11."""
from generate import *
from strong_mps import StrongMPSFixture
from adaptive import pressure
import torch

def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--also-fine",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    start,proc=clock(),cpu()
    data=ART/HERE.parent.name/'data'
    with np.load(data/'val/0011.npz') as d:
        field=d['x24'].ravel()
        projection=d['x12'].ravel()
        wave=d['h2']
    with np.load(ART/BENCH.name/'legal/design.npz') as d:
        codes=d['codes']
    pack,tol,group,_=sample('val',11)
    assert np.array_equal(field,pack['x24'].ravel())
    f=FREQUENCIES[-1]
    info={}
    for n in ((12,24) if args.also_fine else (12,)):
        while pressure()[0]>1 or clock()-start<4*(cpu()-proc): time.sleep(2)
        begin=clock()
        model=StrongMPSFixture(n,f,fine=n==24,held=n==24)
        tic=clock()
        s,ds,cache,err=model.evaluate(field if n==24 else projection,jac=n==12)
        rec=dict(setup_s=tic-begin,solve_wall_s=clock()-tic,max_state=err,ledger=dict(model.ledger))
        if n==12:
            physical=Fixture(n,f)
            a,da,_,actual=physical.evaluate(projection,jac=True)
            rec.update(parent_err=actual,port_rel=rel(s,a),derivative_rel=rel(ds,da))
            xx=projection.copy()
            xx[xx>0]*=.98
            xx+=.001
            warm,_,_,res=model.evaluate(xx,cache=cache)
            cold,_,_,base=physical.evaluate(xx)
            rec.update(warm_port_rel=rel(warm,cold),warm_err=res,base_err=base)
        else:
            w=coded(s[:16,:16],load_states(codes,f,tol))
            p=measured(w,pack['sigma'],group[2],True)
            i,j=np.triu_indices(4)
            margin=(p-wave)[...,i,j]
            rec.update(noisy_remake_rel=rel(p,wave),delta_sigma=float(np.mean(abs(margin)**2)**.5/(np.sqrt(2)*pack['sigma'])))
        print(n,json.dumps(rec),flush=True)
        info[str(n)]=rec
        del model,cache
        torch.mps.empty_cache()
    info.update(wall_s=clock()-start,cpu_s=cpu()-proc)
    write_json(HERE/'strong_check.json',info)

if __name__=='__main__':main()
