"""Cloud CPU numerical closure check. Compare predictions to predictions only."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P))
from stability import quant, solve, Q, rel
from common import (np,SRC,FIT_FREQS,fixtures,design,estimate,symmetric,wall,cpu,take_upper,write_npz)
from contract import TARGETS
from infer import load_layers
from concurrent.futures import ProcessPoolExecutor
import rf,json,platform,scipy
def predict(job):
    name,snr,calibrated=job
    t,c=wall(),cpu()
    with np.load(SRC/'legal'/f'{name}.npz') as z:
        y=symmetric(z[f'coded_{snr}'])
        sigma=float(z[f'coded_sigma_{snr}'])
    gamma,b=design()
    decoded=rf.replay(y,symmetric(b),FIT_FREQS)[0] if calibrated else y
    inp=quant(decoded)
    before=wall()
    x,err=solve(inp,sigma,load_layers())
    after=wall()
    _,h1,h2,e,_,_=estimate(x[-1],fixtures(12,held=True),gamma)
    assert np.isfinite(x).all() and np.isfinite(h1).all() and np.isfinite(h2).all()
    assert max(err,e)<=1e-5
    return dict(target=name,snr=snr,arm='cal' if calibrated else 'ideal',
                input_change=rel(decoded,y),rounding=rel(inp,decoded),max_state=max(err,e),
                inference_s=after-before,predict_s=wall()-after,wall_s=wall()-t,cpu_s=cpu()-c),dict(
                inp=take_upper(inp),layers=x,h1=h1,h2=h2)
def main():
    t=wall()
    rows=[];arrays={}
    jobs=[(n,s,cal) for s in [70,80] for n in TARGETS for cal in [False,True]]
    with ProcessPoolExecutor(2) as pool:
        for r,data in pool.map(predict,jobs,chunksize=1):
            k=f"{r['target']}_{r['snr']}_{r['arm']}"
            for field,v in data.items():arrays[k+'_'+field]=v
            rows.append(r)
            print(k,r['wall_s'],flush=True)
    meta=dict(host=platform.platform(),python=platform.python_version(),scipy=scipy.__version__,
              numpy=np.__version__,quantum=Q,workers=2,wall_s=wall()-t,jobs=rows)
    write_npz(P/'canonical_sealed.npz',meta=json.dumps(meta),**arrays)
def report(path):
    import csv
    from common import EVIDENCE,write_json
    rows=[]
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['meta']))
        assert len(meta['jobs'])==24 and meta['quantum']==Q
        for n in TARGETS:
            for s in [70,80]:
                r=dict(target=n,snr=s)
                for k in ['inp','layers','h1','h2']:
                    a,b=[z[f'{n}_{s}_{arm}_{k}'] for arm in ['ideal','cal']]
                    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                    r[k+'_unequal']=int((a!=b).sum())
                    r[k+'_rel']=rel(b,a)
                    if k=='layers':
                        assert a.shape==(6,1728)
                        for i in range(6):r['layer_'+str(i+1)]=rel(b[i],a[i])
                rows.append(r)
    write_json(EVIDENCE/'cloud_cpu.json',meta)
    with (EVIDENCE/'cloud_closure.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
    print(meta['host'],meta['wall_s'],max(r['max_state'] for r in meta['jobs']),
          {k:sum(r[k] for r in rows) for k in rows[0] if k.endswith('unequal')})
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:report(sys.argv[1])
