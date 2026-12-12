"""Fresh-room replay driver. Only NumPy is required for the default verification."""
import argparse,csv,hashlib,os,subprocess,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TAG=HERE.parent.name
TMP=ROOT/'.artifacts'/TAG/'b'
WORK=Path(os.environ.get('B2_OUT',TMP/'replicate')).resolve()
RESULTS=Path(os.getenv('B2_RESULTS',str(HERE))).resolve()
TASK=HERE.relative_to(ROOT)
OFF=WORK/'offline'
ON=WORK/'online'
DATA=Path('.artifacts')/TAG/'b'
for x in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[x]='1'
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'mpl'))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''

def cp(src,dst,compat=False,config=False):
    b=src.read_bytes()
    if compat:
        s=b.decode('utf8')
        s=s.replace(', *upper]',', upper[0], upper[1]]')
        s=s.replace('[..., *np.triu_indices(n)]','[(Ellipsis,) + np.triu_indices(n)]')
        if src.name=='touchstone_io.py':
            s=s.replace('import skrf as rf','try:\n    import skrf as rf\nexcept ImportError:\n    rf=None  # unused file I/O')
        b=s.encode('utf8')
    if config:
        v=json.loads(b)
        b=json.dumps(dict(geometry_config=v['geometry_config'])).encode('utf8')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if dst.read_bytes()!=b:raise RuntimeError(f'Staged file differs. Use a fresh B2_OUT. {dst}')
    else:
        dst.write_bytes(b)

def stage():
    with (HERE/'b_input_hashes.csv').open(encoding='utf8') as stream:
        hashes={row['relative_to_project_root']:row['sha256'] for row in csv.DictReader(stream)}
    with (HERE/'b_inputs.csv').open(encoding='utf8') as stream:
        parents=list(csv.DictReader(stream))
    for row in parents:
        ident=row['relative_to_project_root']
        original=ROOT/ident
        assert hashlib.sha256(original.read_bytes()).hexdigest()==hashes[ident],ident
        is_source=row['role']=='source'
        cp(original,OFF/ident,compat=is_source)
        if is_source or original.name=='bridge_contract.json':
            cp(original,ON/ident,compat=is_source,config=not is_source)
    assert len(parents)==len(hashes)
    for src in sorted(HERE.glob('*.py')):
        cp(src,OFF/TASK/src.name)
        if src.name in ('run.py','common.py','structured.py','delay8.py','shard.py'):
            cp(src,ON/TASK/src.name)
    assert not list((ON/DATA).glob('vault/*'))
    print('B2 checked',len(parents),'inputs, staged offline and online code in',WORK,flush=True)

def call(root,entry,args=(),results=None):
    env=dict(os.environ)
    env.pop('B2_OUT',None)
    if results is not None:env['B2_RESULTS']=str(results)
    subprocess.run([sys.executable,'-B','-u',str(root/TASK/(entry+'.py')),*args],
                   cwd=root,env=env,check=True)

def verify(results,plot=False):
    call(ROOT,'b_replay',results=results)
    if plot:call(ROOT,'b_figures',results=results)

def full(workers,plot):
    stage()
    flags=['--workers',str(workers)]
    raw=OFF/DATA;online=ON/DATA
    if not (raw/'vault/acquisition.json').is_file():
        for name in ['dev','hardware_dev','generate']:
            call(OFF,name)
    for i in range(18):
        name=f'legal/{i:02d}.npz'
        cp(raw/name,online/name)
    if not (online/'seal.json').exists():call(ON,'run',flags)
    if not (online/'seal8.json').exists():call(ON,'delay8',flags)
    for src in [*sorted((online/'fit').glob('*')),online/'seal.json',online/'seal8.json']:
        cp(src,raw/src.relative_to(online))
    call(OFF,'score',flags)
    call(OFF,'parent_check',flags)
    results=raw/'results'
    for f in raw.glob('b_dev*.csv'):cp(f,results/f.name)
    call(ROOT,'b_tables',results=results)
    verify(results,plot=plot)
    print('Recomputed B2 results',results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=['replay','figures','stage','full'],nargs='?',default='replay')
    parser.add_argument('--workers',choices=[1,2,3],type=int,default=1)
    parser.add_argument('--without-plots',action='store_true')
    a=parser.parse_args()
    if a.operation=='stage':stage()
    elif a.operation=='full':full(a.workers,not a.without_plots)
    else:verify(RESULTS,a.operation=='figures')
