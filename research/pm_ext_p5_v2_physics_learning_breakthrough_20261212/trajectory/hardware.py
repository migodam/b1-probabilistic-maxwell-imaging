"""Paired precision check on training trajectories only. No validation or held-wave reads."""
import csv,json,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
A=R.parents[2]/'.artifacts'/R.parent.name/R.name
def load(folder,i):
    f=A/folder/f'fit{i:03}'
    data=json.loads(f.with_suffix('.json').read_text())
    with np.load(f.with_suffix('.npz')) as w:arr={k:w[k].astype(float) for k in w.files}
    return data,arr
def readouts(q,stage):
    return [(s['k'],s.get('j',0),s.get('accept'),s.get('skipped',False)) for s in q[stage]['steps']]
def main():
    t=time.perf_counter();pc=time.process_time()
    rows=[]
    for i in range(10):
        a,x=load('fit',i)
        b,y=load('hardware',i)
        assert a['idx']==i==b['idx'] and a['sigma']==b['sigma']
        assert a['machine']['hardware']=='Tesla T4' and b['machine']['hardware']=='NVIDIA L4'
        q=dict(idx=i,t4_s=a['elapsed_s'],l4_s=b['elapsed_s'],fit_T4=a['fit_start'],fit_L4=b['fit_start'])
        for tag in ('coarse','block'):
            q[tag+'_equal']=int(readouts(a,tag)==readouts(b,tag))
            q[tag+'_max_pde']=max(rec['error'] for p in (a,b) for rec in p[tag]['audits'])
            assert q[tag+'_max_pde']<1.e-5
        for k in ('x','h','v'):
            q[k+'_relative']=float(np.linalg.norm(y[k]-x[k])/max(np.linalg.norm(x[k]),1.e-15))
            q[k+'_peak']=float(abs(y[k]-x[k]).max())
            q[k+'_equal']=int(np.array_equal(y[k],x[k]))
        rows.append(q)
        lag=(time.process_time()-pc)/.20-(time.perf_counter()-t)
        if lag>.025:time.sleep(lag)
    with (R/'evidence/hardware.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print('hardware comparisons',len(rows))
    for k in ('x','h','v'):
        a=np.array([r[k+'_relative'] for r in rows])
        print(k,'median',float(np.median(a)),'max',float(a.max()))
    print('acceptance matches',*[sum(q[c+'_equal'] for q in rows) for c in ('coarse','block')])
if __name__=='__main__':main()
