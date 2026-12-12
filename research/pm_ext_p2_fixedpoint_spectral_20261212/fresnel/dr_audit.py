"""Post hoc extension of the fixed-material DR forward trace, never used for selection."""
from physics import *
from evaluate import EVID,csvwrite
from fixed_trace import probe
import argparse,csv
def compare(t):
    with np.load(OUT/t/'DBIM/sealed.npz') as z:
        idx=z['idx']; x=z['chi'].ravel()[idx]
    with np.load(OUT/t/'input/7250.npz') as z: b=S(f=7250,**dict(z))
    all_rows=[]
    for loaded,tag,ref in [(False,'open','open'),(True,'loaded','virtual')]:
        start=time.perf_counter(); cpu=time.process_time()
        shape(b,loaded);cayley(b)
        rows=probe(b,x,'DR',ref,t,cap=1200)
        with (EVID/f'{t}_{tag}_trajectory.csv').open() as stream:
            prev=[r for r in csv.DictReader(stream) if r['arm']=='DR']
        for key in ('loaded','original','current_error'):
            np.testing.assert_allclose([float(r[key]) for r in prev],[r[key] for r in rows[:len(prev)]],rtol=1e-7,atol=1e-12)
        rows[-1].update(wall=time.perf_counter()-start,cpu=time.process_time()-cpu)
        all_rows.extend(rows)
        print(t,ref,rows[-1],flush=True)
    csvwrite(f'{t}_dr_extended.csv',all_rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--targets',nargs='+',default=TARGETS,choices=TARGETS)
    a=p.parse_args()
    for t in a.targets:compare(t)
