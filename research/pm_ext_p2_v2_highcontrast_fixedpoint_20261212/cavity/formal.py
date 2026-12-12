"""Frozen equal-cost modal experiment, split tightly between training and scoring."""
from fit import *
import platform,subprocess
ARMS=['DBIM','Port','CIE','Bare','Adaptive','Fisher','Joint','Multi']
CASES=[s+'_e'+str(e).zfill(2) for e in [9,6,12] for s in ['shell','hollow','gap']]
def train(p,dest,arm,limit=90):
    j=Job(p,arm,limit)
    h=np.array([2.55,1.,.65,.27,.09,H0])
    c=[1,2,3,5,6,6]
    if arm in ('DBIM','Fisher'):c=[1,2,3,4,5,6]
    if arm=='Joint':c=[6]*6
    if arm in ('DBIM','Fisher','Bare'):h[:]=H0
    if arm=='Adaptive':
        # Damp the measured, not hidden, resolvent. Clip at the passive port limit.
        width=1./np.median(np.linalg.svd(j.O[:3],compute_uv=False)[:,0])
        adjust=np.clip(width/.10,.5,1.8)
        h[1:5]=np.minimum(h[1:5]*adjust,2.55)
    if arm=='CIE':j.solve([(H0,6,105)]*2,.01)
    elif arm=='Multi':
        for start in (.025,.8,2.,4.):
            j.solve([(H0,1,14),(H0,3,14),(H0,6,24)],.01,np.full(N**3,start))
            if j.elapsed()>limit:break
    else:j.solve(list(zip(h,c,[30]*5+[60])),.01)
    j.finish(dest/(p.stem+'_'+arm))
def main():
    out=BASE/'formal'
    out.mkdir(parents=True,exist_ok=True)
    from threadpoolctl import threadpool_info
    info=dict(os=platform.platform(),cpu=platform.processor(),python=sys.version,numpy=np.__version__,
        blas=[{k:v for k,v in item.items() if k not in ['filepath','prefix']} for item in threadpool_info()])
    if Path('/proc/cpuinfo').exists():info['cpu']=next(line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in line)
    (out/'env.json').write_text(json.dumps(info,indent=2))
    assert all(t['num_threads']==1 for t in info['blas'])
    for k,case in enumerate(CASES):
        for arm in np.roll(ARMS,k).tolist():
            packet=BASE/'24/legal'/(case+'.npz')
            if (out/(case+'_'+arm+'.npz')).exists():continue
            train(packet,out,arm)
    print('done',flush=True)
if __name__=='__main__':main()
