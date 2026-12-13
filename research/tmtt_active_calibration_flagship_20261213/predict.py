"""Blind inference and legacy P4 replay. No import of any score or acquisition script."""
from engine import *
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import traceback
def task(group):
    batch,folder,paths=group; profile=None
    for token,path in paths:
        dest=O/batch/'pred'/(token+'.npz');desc=dest.with_suffix('.json')
        if desc.exists() and dest.exists():continue
        try:
            with np.load(path) as x:
                if 'c' in x:
                    if profile is None:
                        base=np.load(folder/'ab'/(str(x['ab'])+'.npz'))['prefix']
                        t=tick();profile=prepare(base,setup(base.shape[-1]),DEFAULT);cost=tick()-t
                    wave=np.concatenate([base,x['c'][None]])
                else:wave=x['wave' if 'wave' in x else 'legal_raw_wave']
            result,record=calibrate('downstream',wave=wave,profile=profile)
            if profile is not None:result['shared_profile_cost']=cost
        except Exception as e:
            traceback.print_exc();result=dict(status='error');record=dict(failure=repr(e))
        save(dest,**result);dump(desc,record)
        print(batch,token,result['status'],result.get('time'),flush=True)
def main(batch,workers):
    start=tick();folder=O/batch/'legal';groups={}
    if batch=='fault':
        folder=ROOT/'.artifacts'/K.name/'freq/inputs'
        for p in sorted((folder/'c').glob('*.npz')):
            with np.load(p) as z:groups.setdefault(str(z['ab']),[]).append((p.stem,p))
    elif batch=='legacy':
        folder=ROOT/'.artifacts'/A.name/'a'
        for key,path in [('f05','fresh/legal/r0008'),('n10','legal/r0064'),('n04t1','legal/r0071')]:
            groups[key]=[(key,folder/(path+'.npz'))]
    else:
        for p in sorted(folder.glob('*.npz')):groups[p.stem]=[(p.stem,p)]
    count=sum(map(len,groups.values()))
    assert count=={'blind':12,'fault':120,'legacy':3}.get(batch,count)>0
    jobs=[(batch,folder,g) for g in sorted(groups.values(),key=len,reverse=True)]
    with ProcessPoolExecutor(workers) as pool:list(pool.map(task,jobs))
    states={}
    for _,_,group in jobs:
        for token,_ in group:
            with np.load(O/batch/'pred'/(token+'.npz')) as x:
                states[token]=str(x['status'])
                if states[token]=='ok':assert np.isfinite(x['q']).all() and np.allclose(x['q'],evaluate(x,x['frequency']),atol=1e-11,rtol=1e-10)
    dump(O/batch/'sealed.json',dict(utc=datetime.now(timezone.utc).isoformat(),workers=workers,states=states,time=tick()-start))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
