"""Experiment series on the high-dimensional resonator, using the same physical selection gate."""
from inverse import *
import argparse,subprocess
from zipfile import ZipFile,ZIP_DEFLATED
DEV=['t03','t08','t05']
def protocols(run):
    if run=='dev1':
        return {'Legacy12':('Port',12,'xyz3'),'Port12':('Port',12),'Port20':('Port',20),
                'Port28':('Port',28),'SoftPort20':('SoftPort',20)}
    if run=='dev2':
        return {m:('surface',m,20) for m in ('Bare','Port','Soft','SoftPort')}|{'NoBlur':('surface','SoftPort',20,0)}
    if run=='dev3':
        return {m:('surface',m,20,32,'clip') for m in ('SoftPort','Port','DBIM','Fisher','CIE','PortLM')}
    if run in ('known','blind'):
        return {m:('surface',m,20,32,'timed') for m in ('Bare','Port','Soft','SoftPort','DBIM','Fisher','CIE','PortLM')} | {
            m:('sweep',m) for m in ('Sweep','SweepPort')}
    raise ValueError(run)
def batch(run,cohort,arms=None,names=None,budget=90.):
    t=perf_counter();op=Cosine()
    assembly=perf_counter()-t
    if arms is None:arms=protocols(run)
    directory=ROOT/cohort/'legal'
    if names is None:names=DEV if run.startswith('dev') else sorted(p.stem for p in directory.glob('t*.npz'))
    assert names
    work=ROOT/run
    if (work/'sealed.json').exists():raise RuntimeError('already sealed')
    work.mkdir(parents=True,exist_ok=True)
    expected=[]
    for j,name in enumerate(names):
        packet=directory/(name+'.npz')
        for method in np.roll(list(arms),j).tolist():
            dest=work/'fits'/(name+'_'+method)
            expected.append(dest.with_suffix('.npz'))
            if expected[-1].exists() and dest.with_suffix('.csv').exists():continue
            args=arms[method]
            if args[0]=='sweep':
                from sweep import sweep
                sweep(op,packet,dest,budget,assembly,*args[1:])
                continue
            if args[0]=='surface':
                from surface import run_surface
                run_surface(op,packet,dest,budget,assembly,*args[1:])
                continue
            inst=Timed(op,packet,dest,budget,assembly)
            try:voxel(inst,*args)
            except TimeoutError:inst.rows[-1]['reason']='timeout'
            inst.finish()
    assert set(expected)==set((work/'fits').glob('*.npz'))
    sealed={str(p.relative_to(work)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(expected)}
    for p in sorted((work/'fits').glob('*.csv')):
        sealed[str(p.relative_to(work))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (work/'sealed.json').write_text(json.dumps(sealed,indent=2))
    print('sealed',run,len(expected),round(perf_counter()-t,2),flush=True)
def bundle(key):
    with ZipFile(ROOT/(key+'.zip'),'w',ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted((ROOT/key).rglob('*')):
            if f.is_file() and f.suffix in ['.npz','.csv','.json','.txt']:z.write(f,f.relative_to(ROOT))
    print('bundled',key,flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--cohort',default='fixed')
    p.add_argument('--stage',choices=['train','score','both','bundle'],default='both')
    args=p.parse_args()
    if args.run in ('known','blind'):
        assert args.cohort==('fresh' if args.run=='blind' else 'fixed')
    if args.stage in ('both','train'):batch(args.run,args.cohort)
    if args.stage in ('both','score'):
        subprocess.run([sys.executable,'-B','-u',str(HERE/'grade.py'),'--run',args.run,'--cohort',args.cohort],check=True)
    bundle(args.run)
if __name__=='__main__':main()
