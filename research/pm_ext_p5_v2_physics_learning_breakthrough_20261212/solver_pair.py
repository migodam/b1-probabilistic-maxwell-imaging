"""Reproduce the P5 first subproblem and change only the box solver. Development samples only."""
from ports import *
from contract import real_rows
import common as p5
from lm import boxqp
from queue_jobs import pressure
import time
def example(case,y,sigma):
    # Exactly the P5 first step and bounds. The two residuals share every bit of the tangent.
    x=p5.start()
    obj=p5.make_problem(y,sigma)
    obj.use_bands(1)
    measured,op=obj.evaluate(x)
    pred=coded(obj.snapshot[0],design()[0][0])
    recovered=rf.replay(y,design()[1])[0]
    assert np.array_equal(quant(y),quant(recovered))
    waves=real_rows(take_upper(pred-y[0]))/sigma/np.sqrt(NC)
    assert np.array_equal(waves,measured[:len(waves)])
    other=measured.copy()
    other[:len(waves)]=real_rows(take_upper(pred-recovered[0]))/sigma/np.sqrt(NC)
    g,h=[op.rmatvec(v) for v in [measured,other]]
    lam=24/NC
    G=op.matmat(np.eye(len(x)))[:len(waves)]
    H=G.T@G+(obj.penalty.T@obj.penalty).toarray()/NC
    H.flat[::len(x)+1]+=lam
    check=np.sin(np.arange(len(x))*1.73)
    err=rel(H@check,op.rmatvec(op.matvec(check))+lam*check)
    assert err<1e-11
    mu=24.15/NC
    lo,hi=np.maximum(0,x-.8),np.minimum(5.5,x+.8)
    def defect(u,q):
        v=H@(u-x)+q
        v[(u<=lo+0.)&(v>0.)]=0.
        v[(u>=hi-0.)&(v<0.)]=0.
        return float(np.linalg.norm(v))
    def method(q,k):
        if k:
            d,m=p5._lbfgsb_step(op,q,x,lo,hi,lam,k)
            return np.clip(x+d,lo,hi),m['inner_iterations']
        assert not lo.any()
        u,m=boxqp(H,H@x-q,x,hi)
        return u,m['pivots']
    for k in [1,10,20,40,60,0]:
        t=clock()
        a,i=method(g,k)
        b,j=method(h,k)
        diff=np.linalg.norm(a-b)
        rem=defect(a,g)+defect(b,h)
        exact=np.linalg.norm(g-h)/mu
        yield dict(sample=case,method='L-BFGS-B' if k else 'pivot',cap=k or 16,
          iter_y=i,iter_cal=j,wave_rel=rel(recovered,y),grad_rel=rel(h,g),lambda_lower=mu,
          hess_check=err,exact_bound=exact,defect_sum=rem,bound_with_defects=exact+rem/mu,
          step_abs=diff,step_rel=rel(b-x,a-x),excess_ratio=diff/max(exact,1e-30),two_solve_s=clock()-t)
def main():
    t=clock();p=cpu();rows=[]
    files=[p5.ART/'training/032.npz']+[J/'data/val'/f'{i:04d}.npz' for i in range(5)]
    for i,path in enumerate(files):
        while pressure()!=1 or (clock()-t)*.18<cpu()-p:time.sleep(3)
        with np.load(path) as obs:
            if i==0:assert str(obs['split'])=='diagnosis'
            rr=list(example(('P5-' if i==0 else 'val-')+path.stem,obs['y'],float(obs['sigma'])))
            rows+=rr
            assert all(q['step_abs']<=q['bound_with_defects']+2.e-12 for q in rr)
            print(path.stem,rr[-1]['grad_rel'],rr[-1]['exact_bound'],rr[-2]['step_abs'],rr[-1]['step_abs'],flush=True)
    write_csv(E/'solver_pair.csv',rows)
    write_json(E/'solver_pair.json',dict(wall_s=clock()-t,cpu_s=cpu()-p,device='CPU',n=len(files)))
if __name__=='__main__':main()
