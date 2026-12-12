"""Offline endpoint audit at fixed accepted iterates. No measured TP is required."""
from pathlib import Path
import json
import numpy as np

INDEX=(0,3,6,12,20)
METHODS=('LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE')
def points(root,t):
    for phase,path,arms in [('first',root,('Native',)+METHODS),('h1',root/'h1',METHODS)]:
        for arm in arms:
            p=path/t/arm
            meta=json.loads((p/'receipt.json').read_text())
            rows=[v for v in meta['history'] if v['n']==24 and v.get('accepted') and v.get('eligible')]
            selected=meta['best']['id']
            assert rows[-1]['id']==selected
            for i,r in enumerate(rows):
                if i in INDEX or r['id']==selected:
                    yield dict(phase=phase,arm=arm,index=i,wall=r['wall'],fit=r['fit'],
                               final=r['id']==selected,id=r['id'],name=f'{phase}_{arm}_{i}')
def trace(t):
    from campaign import (OUT,request_packet,Calibration,DATA,checkseal,digest,active,sync,cp,
                          clock,Green,Experiment,split,host,save_json,seal)
    dest=OUT/'checkpoints'/t
    if (dest/'trace_seal.json').exists():checkseal(dest/'trace_seal.json');return
    dest.mkdir(parents=True,exist_ok=True)
    rows=list(points(OUT,t))
    keys=request_packet(t)
    keys=keys[(keys[:,0]>=7500)&(keys[:,4]==1)]
    assert len(keys)==6561 and np.array_equal(np.unique(keys[:,0]),[7500,7750,8000])
    cal=Calibration.load(DATA/'calibration.json')
    live={};waves=np.empty((len(rows),len(keys)),np.complex128)
    residuals=np.empty((len(rows),3,36))
    for i,r in enumerate(rows):
        p=(OUT if r['phase']=='first' else OUT/'h1')/t/r['arm']
        checkseal(p/'fit_seal.json');checkseal(p/'readout_seal.json')
        r['material_hash']=digest(p/'sealed.npz')
        r['seconds']=0.
        with np.load(p/'sealed.npz') as z:x=cp.asarray(z['proposals'][r['id']].ravel(),'f')
        live[i]=(x,active(x))
    plans={};setups=[]
    for fidx,(f,ix) in enumerate(split(keys).items()):
        tic=clock()
        k=keys[ix];pp=k.copy();pp[:,4]=0
        union,inv=np.unique(np.r_[k,pp],axis=0,return_inverse=True)
        model=Experiment(cal,24,union,Green(24,f,plans))
        sync();setups.append(clock()-tic)
        for i,(x,idx) in live.items():
            tic=clock()
            s=model.audit(x,idx)
            raw=host(s.pred[model.ix])*model.scale
            u,v=np.split(raw[inv.ravel()],2)
            waves[i,ix]=model.cal.map_wave(u,k[:,4],v)
            residuals[i,fidx]=s.res
            sync();rows[i]['seconds']+=clock()-tic
        print(t,f,len(rows),float(np.max(residuals[:,fidx])),flush=True)
    np.savez_compressed(dest/'trace.npz',keys=keys,wave=waves,residuals=residuals)
    save_json(dest/'trace.json',dict(checkpoints=rows,setup=setups,code=digest(Path(__file__))))
    seal(dest,'trace_seal',['trace.json','trace.npz'])
if __name__=='__main__':
    from second import OUT,FINE,FINE_ARMS,TARGETS,all_sealed,hseal,headers,checkseal,zip_file,clock
    headers();all_sealed();hseal()
    for t in TARGETS:
        for phase in ('first','h1'):
            for a in FINE_ARMS:checkseal(FINE/phase/t/a/'fine_seal.json')
    tic=clock()
    for t in TARGETS:trace(t)
    zip_file('checkpoints',[OUT/'checkpoints'])
    print('All matched readouts',clock()-tic,flush=True)
