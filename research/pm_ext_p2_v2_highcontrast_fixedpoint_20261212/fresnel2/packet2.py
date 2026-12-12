"""Prepare a new private GPU replay. Only the official PP packets and empty keys leave local storage."""
from pathlib import Path
import hashlib, json, zipfile, sys
import numpy as np
D=Path(__file__).resolve().parent
SRC=D.parent/'fresnel'
ROOT=D.parents[2]
OLD=ROOT/'research/port_maxwell_gpu_fresnel_20261207'
SOURCE=ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed'
CACHE=ROOT/'.artifacts'/D.parent.name/D.name
TARGETS=('target-01','target-03')
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def collect(phase):
    if phase=='forward':
        return {k:D/k for k in ('forward2.py','FORWARD_ZH.md')}
    if phase=='diagnostic':
        p=SRC/'endpoints.py'
        legal=json.loads((SRC/'evidence/provenance.json').read_text())
        assert sha(p)==legal['diagnostic']['endpoints.py']
        return {'endpoints.py':p,'SPECTRUM_ZH.md':D/'SPECTRUM_ZH.md','diagnostic2.py':D/'diagnostic2.py'}
    out={}
    for p in [OLD/'bench_dyadic.py',*(OLD/'refine'/k for k in ('fresnel_dbim.py','cie3d.py','kernel3.py','batched_vie.py')),
              *(SRC/k for k in ('physical.py','inverse.py','campaign.py'))]:
        out[p.name]=p
    out['data/calibration.json']=SOURCE/'calibration.json'
    for t in TARGETS:
        for suffix in ('fit','predict_keys'):
            p=SOURCE/f'{t}_{suffix}.npz'
            with np.load(p,allow_pickle=False) as z:
                k=z['keys']
                assert k.shape[1]==5 and len(k)==len(np.unique(k,axis=0))
                if suffix=='fit':
                    assert set(z.files)=={'keys','waveform'} and len(k) in (28107,28081)
                    assert not k[:,4].any() and set(k[:,0])==set(range(4000,7251,250))-{5250}
                    assert z['waveform'].shape==(len(k),) and np.isfinite(z['waveform']).all()
                else:
                    assert len(k)==45927 and set(z.files)=={'keys'}
            out['data/'+p.name]=p
    legal=json.loads((SRC/'evidence/provenance.json').read_text())
    for k,p in out.items():assert sha(p)==legal['inputs' if k.startswith('data/') else 'code'][k]
    names=['probe.py','DESIGN_ZH.md']
    if phase in ('native','pilot','official'):names+=['native.py','NATIVE_ZH.md']
    if phase in ('pilot','official'):names+=['prior2.py','protocol.py','PILOT_ZH.md']
    if phase=='official':
        names+=['FREEZE_ZH.md','selection.py','official.py']
        for k in ('gpu_backend.py','block_recycle.py','fourier_local.py'):
            out[k]=OLD/'refine'/k
            assert sha(out[k])==legal['addon'][k]
    assert phase in ('probe','native','pilot','official')
    for k in names:out[k]=D/k
    return out
def pack(phase):
    base=collect(phase)
    hashes={k:sha(v) for k,v in base.items()}
    CACHE.mkdir(parents=True,exist_ok=True)
    for k,v in base.items():
        if k.endswith('.py'):compile(v.read_text(),k,'exec')
    info=json.dumps(hashes,indent=1,sort_keys=True)
    path=CACHE/f'{phase}.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in base.items():z.write(p,name)
        z.writestr(f'{phase}.json',info)
    (CACHE/f'{phase}.json').write_text(info)
    print(path.name,path.stat().st_size,sha(path))
if __name__=='__main__':pack(sys.argv[1])
