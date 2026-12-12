"""Reproduce one inference through the public engine. Select by shape, before scoring."""
from settings import WORK,ROOT,HERE,np,json,table
from pathlib import Path
import hashlib,subprocess,sys,time,os

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def first_2_port():
    for p in sorted((WORK/'inputs'/'c').glob('*.npz')):
        with np.load(p,allow_pickle=False) as src:
            if src['c'].shape==(141,2,2):return p
    raise RuntimeError('No two-port packet')

def run():
    if not (WORK/'closed.json').exists():raise RuntimeError('Wait for sealed batch')
    if (WORK/'broad.npz').exists():raise FileExistsError('Use empty output')
    path=first_2_port()
    engine=HERE.parent/'engine.py'
    elapsed=time.perf_counter()
    parts=[engine,path,WORK/'broad.npz','--ab-dir',WORK/'inputs'/'ab']
    cmd=[os.path.relpath(p,ROOT) if isinstance(p,Path) else p for p in parts]
    subprocess.run([sys.executable,*cmd],check=True,cwd=ROOT)
    meta=dict(packet=path.stem,packet_sha=sha(path),engine_sha=sha(engine),
              argv=['python',*cmd],wall_s=time.perf_counter()-elapsed)
    (WORK/'broad.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Completed external engine call on',path.stem,flush=True)

def verify():
    if not (WORK/'broad.json').exists():return
    meta=json.loads((WORK/'broad.json').read_text())
    path=WORK/'inputs'/'c'/(meta['packet']+'.npz')
    if path.is_file():
        assert path==first_2_port() and sha(path)==meta['packet_sha']
    with np.load(WORK/'broad.npz',allow_pickle=False) as cli,np.load(WORK/'pred'/path.name,allow_pickle=False) as batch:
        fields=['q','X']
        result=dict(id=path.stem,wall_s=meta['wall_s'],engine_s=float(cli['total_wall']),
                    engine_sha=meta['engine_sha'],packet_sha=meta['packet_sha'])
        for key in fields:
            left=cli[key]; right=batch['adaptive_'+key]
            assert left.shape==right.shape and np.isfinite(left).all()
            result[key+'_max_abs']=float(np.max(abs(left-right)))
            result[key+'_identical']=int(np.array_equal(left,right))
        alerts=[k for k in cli if k.startswith('alert_')]
        result.update(alerts=len(alerts),alerts_identical=sum(np.array_equal(cli[k],batch[k[6:]]) for k in alerts))
    print('Single packet verification',result)
    table('broad.csv',[result])

if __name__=='__main__':
    if sys.argv[1:]==['run']:run()
    else:verify()
