"""Offline sender allow-list. No scoring files or measurement archives in the online ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, sys
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
CACHE=ROOT/'.artifacts'/D.parent.name/'fresnel'
ORI=ROOT/'research/port_maxwell_gpu_fresnel_20261207'
DATA=ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed'
OWN=('physical.py','inverse.py','campaign.py')
SOURCE=('fresnel_dbim.py','cie3d.py','kernel3.py','batched_vie.py')
TARGETS=('target-01','target-03')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def make(kind):
    assert kind in ('code','inputs','dev','addon')
    files={}
    if kind=='addon':
        files={'second.py':D/'second.py','FREEZE_H1_ZH.md':D/'FREEZE_H1_ZH.md'}
        files.update({k:ORI/'refine'/k for k in ('gpu_backend.py','fourier_local.py','block_recycle.py')})
        for k,p in files.items():
            if k.endswith('.py'):compile(p.read_text(),str(p),'exec')
    elif kind=='inputs':
        files['data/calibration.json']=DATA/'calibration.json'
        for t in TARGETS:
            for ty in ('fit','predict_keys'):
                fn=f'{t}_{ty}.npz'
                with np.load(DATA/fn,allow_pickle=False) as f:
                    k=f['keys']
                    assert k.ndim==2 and k.shape[1]==5 and len(k)==len(np.unique(k,axis=0))
                    if ty=='fit':
                        assert set(f.files)=={'keys','waveform'} and np.all(k[:,4]==0)
                        assert set(k[:,0])==set(range(4000,7251,250))-{5250}
                        assert f['waveform'].shape==(len(k),) and np.isfinite(f['waveform']).all()
                    else:
                        assert set(f.files)=={'keys'} and len(k)==45927
                files['data/'+fn]=DATA/fn
    else:
        files={f:D/f for f in OWN if kind!='dev' or (D/f).is_file()}
        files.update({f:ORI/'refine'/f for f in SOURCE})
        files['bench_dyadic.py']=ORI/'bench_dyadic.py'
        if (D/'FREEZE_ZH.md').exists():files['FREEZE_ZH.md']=D/'FREEZE_ZH.md'
        for key,file in files.items():
            if key.endswith('.py'):compile(file.read_text(),str(file),'exec')
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest={f:digest(p) for f,p in files.items()}
    receipt=json.dumps(manifest,sort_keys=True,indent=1)
    pack=CACHE/f'{kind}.zip'
    with ZipFile(pack,'w',ZIP_DEFLATED) as bundle:
        for name,p in files.items():bundle.write(p,name)
        bundle.writestr(kind+'.json',receipt)
    (CACHE/f'{kind}.json').write_text(receipt)
    print(kind,len(files),pack.stat().st_size,digest(pack))
if __name__=='__main__':make(sys.argv[1])
