"""Private replay from the exact legal view. Neither command scores held data."""
import os,sys,json,zipfile,hashlib,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
STAGES=('probe','native','pilot','official','diagnostic','forward')
JOBS=(('probeRun','probe','probe_done'),('nativeRun','native','native_done'),('pilotRun','protocol','pilot_done'),
      ('officialRun','official','fine_target-03'),('diagRun','diagnostic2','diagnostics'),('waveRun','forward2','forward_done'))
def pack():
    from packet2 import collect,sha,CACHE
    expected=json.loads((D/'evidence/provenance.json').read_text())
    CACHE.mkdir(exist_ok=True,parents=True)
    data={}
    for stage in STAGES:
        entries=collect(stage)
        manifest={k:sha(p) for k,p in entries.items()}
        assert manifest==expected[stage],stage
        for name,p in entries.items():
            if name in data:assert data[name]==p
            data[name]=p
        dest=CACHE/(stage+'.json')
        if dest.is_file():assert json.loads(dest.read_text())==manifest
        else:dest.write_text(json.dumps(manifest,indent=1,sort_keys=True))
        data[stage+'.json']=dest
    data['replay2.py']=D/'replay2.py'
    dest=CACHE/'private_replay.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in data.items():z.write(p,name)
    print('Private PP-only package',dest,len(data),sha(dest))
def run():
    # The independent machine receives only this bundle.
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],check=True)
    for stage in STAGES:
        for k,digest in json.loads((D/(stage+'.json')).read_text()).items():
            assert hashlib.sha256((D/k).read_bytes()).hexdigest()==digest,k
    for tag,program,sealed in JOBS:
        p=D/(tag+'.log')
        if (D/(sealed+'.zip')).is_file() and p.is_file():
            print('Already archived',tag,flush=True)
            continue
        print('Starting',tag,flush=True)
        with p.open('a') as f:
            subprocess.run([sys.executable,'-u',program+'.py'],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
        assert (D/(sealed+'.zip')).is_file()
if __name__=='__main__':
    if sys.argv[1:] == ['pack']:pack()
    elif sys.argv[1:] == ['run']:run()
    else:raise SystemExit('Usage: replay2.py pack | run')

