"""Fixed diagnostic. Make the known intervention outside the detector call."""
from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];OUT=ROOT/'.artifacts'/HERE.name
sys.path.insert(0,str(HERE/'freq'))
import numpy as np,time,csv
LEVELS=np.array([0,.01,.02,.05,.1,.2,.5,1,2,5,15])
def prepare():
    with (HERE/'freq/results/views.csv').open() as fp:
        normal=[r for r in csv.DictReader(fp) if r['condition'].startswith('gauss')]
    assert len(normal)==48
    path=OUT/'phase_inputs'
    path.mkdir(exist_ok=True,parents=True)
    for r in normal:
        k=int(r['object'])*4+int(r['repeat'])
        with np.load(OUT/'freq/inputs/c'/(r['id']+'.npz')) as f:
            assert str(f['ab'])==r['front']
            np.savez(path/f'k{k}.npz',c=f['c'],ab=f['ab'])
def fit():
    if hasattr(os,'nice'):os.nice(5)
    from front_v2 import run_case
    from mechanism import evidence
    from settings import WORK,savez
    for k in range(48):
        dest=OUT/'limits'/f'k{k}.npz'
        if not dest.exists():
            start=time.perf_counter();cpu=time.process_time()
            with np.load(OUT/'phase_inputs'/f'k{k}.npz') as z:c=z['c'];name=str(z['ab'])+'.npz'
            run_case(WORK/'inputs/ab'/name)
            with np.load(WORK/'cache'/name) as z:front=dict(z)
            rng=np.random.default_rng(2612127700+k)
            pos=int(rng.integers(1,140));sign=rng.choice([-1,1])
            records=[]
            for level in LEVELS:
                test=c.copy();test[pos]*=np.exp(1j*np.deg2rad(sign*level))
                records.append(evidence(front,test))
            savez(dest,**{q:np.stack([r[q] for r in records]) for q in ('jump','phase','shift','score','drop')},
                  pos=pos,sign=sign,levels=LEVELS,cpu=time.process_time()-cpu,wall=time.perf_counter()-start)
        print('SAVED',dest.relative_to(OUT),flush=True)
def score():
    import itertools
    results=[];summary=[]
    for k in range(48):
        with np.load(OUT/'limits'/f'k{k}.npz') as d:
            pos=int(d['pos']);np.testing.assert_array_equal(d['levels'],LEVELS)
            for j,m in enumerate(LEVELS):
                jump=d['jump'][j];chosen=int(jump[pos] and m>0)
                results.append(dict(i=k//4,repeat=k%4,angle=m,signed_angle=m*d['sign'],bin=pos,hit=chosen,
                    fp=int(jump.sum()-chosen),n_drops=int(d['drop'][j].sum()),shift=int(d['shift'][j]),
                    estimated=np.rad2deg(d['phase'][j,pos]),score=d['score'][j,pos],cpu=float(d['cpu']),wall=float(d['wall'])))
    for m in LEVELS:
        a=[r for r in results if r['angle']==m]
        summary.append(dict(angle=m,detected=sum(r['hit'] for r in a),
            all_four=sum(all(r['hit'] for r in a if r['i']==i) for i in range(12)),
            fp=sum(r['fp'] for r in a),drops=sum(r['n_drops'] for r in a),shift=sum(bool(r['shift']) for r in a)))
    for name,rows in [('limits',results),('limits_summary',summary)]:
        path=HERE/'results'/(name+'.csv');path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':
    for cmd in sys.argv[1:]:{'prepare':prepare,'fit':fit,'score':score}[cmd]()
