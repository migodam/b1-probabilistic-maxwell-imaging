"""Archive paths, event logic, training-only copy and predeclared trigger."""
import os,sys,csv,itertools,json,shutil
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
R=P.parents[1];A=R/'research/paper_a_vpd_p0p1_validation_20261216'
D=P/'data';W=Path(os.environ.get('ABC_WORK',R/'.artifacts'/P.name))/'a'
BANDS=['II','III'];MAIN=['DBIM','Frozen','VPD'];ctrl=['VPD','Refresh']
def key(b,r):return f'yee_{b}_cal_{r}'
def name(b,r,m):return key(b,r)+'_'+m
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rr):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(s for r in rr for s in r)));w.writeheader();w.writerows(rr)
def init():
    out=W/'input'
    for rel in ['cases.py','design.py']+['source/'+k+'.py' for k in ('contract','dyad','fast','field','fit','optimizer','tg_current','vpd_evidence/compare')]:
        f=out/rel; f.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(A/rel,f)
    for b,r in itertools.product(BANDS,range(2)):
        q=Path('data/train')/(key(b,r)+'.npz');(out/q).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(A/q,out/q)
    print('training-only copy',out.name)
def trail(q,i):
    best=np.inf;ix=-1;rej=0;trial=0;now=0;first=-1
    for t,(j,k,sec) in enumerate(q['clock']):
        k=int(k);j=int(j); paid=bool(sec<=q['cap'])
        if not k:
            np.testing.assert_array_equal(q['states'][now,i],q['states'][t,i])
            value=q['aux'][t,i];now=t;lam=.3
        prev=now;before=value;ll=lam;take=False
        if paid and q['raw'][t,i]<best:
            best=q['raw'][t,i];ix=t
        if k and paid:
            trial+=1;take=bool(q['aux'][t,i]<value)
            if take:
                value=q['aux'][t,i];now=t
                if first<0 and np.linalg.norm(q['states'][now,i]-q['states'][prev,i])>0:first=t
            else:rej+=1
            lam=min(1e9,max(1e-6,lam*float(np.float32(.43 if take else 5.5))))
        assert best==q['best'][t,i]
        yield dict(row=t,stage=j,step=k,trial=trial,elapsed_s=sec,paid=int(paid),before=prev,current=now,returned=ix,accepted=int(take),first=int(t==first),rejections=rej,lambda_before=ll,aux_before=before)
    assert ix==q['idx'][i] and best==q['train'][i]
    np.testing.assert_array_equal(q['states'][ix,i],q['x'][i])
def oldchecks():
    # Offline on existing, already locked estimates, entirely separate from the new pair.
    sys.path.insert(0,str(A/'source')); from objects3 import score
    out=[]
    for b,r,m in itertools.product(BANDS,range(2),MAIN):
        p=A/'data/fit'/(name(b,r,m)+'.npz')
        q=dict(np.load(p))
        for i in range(3):
            tr=list(trail(q,i));k=next((v['row'] for v in tr if v['first']),0);idx=q['idx'][i]
            obj='Y%02d'%(r*3+i+1);truth=np.load(A/'data/offline'/(obj+'.npz'))['x']
            def metric(t):return score(q['states'][t,i].reshape(8,8,8),truth)['fine_rel']
            out.append(dict(object=obj,band=b,method=m,stop=q['stop'][i],first_nonzero=k,first_L2=metric(k),
                            idx=idx,selected_L2=metric(idx),last_L2=metric(tr[-1]['current']),rejected=tr[-1]['rejections'],
                            selected_rejected=int(tr[idx]['step']>0 and not tr[idx]['accepted'])))
    save(D/'A_archive_check.csv',out)
    for m in MAIN:
        z=[u for u in out if u['band']=='II' and u['method']==m]
        print(m, 'first',np.round([u['first_L2'] for u in z],4),'selected',np.round([u['selected_L2'] for u in z],4),'selected rejected',sum(u['selected_rejected'] for u in z))
if __name__=='__main__':
    init();oldchecks()
