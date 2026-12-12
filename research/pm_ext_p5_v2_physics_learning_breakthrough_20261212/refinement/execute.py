"""One process per solve. Close a pair on one backend and keep an atomic inventory."""
import argparse,zipfile,sys,os,time,subprocess,json,platform
from pathlib import Path
Z=Path(__file__).resolve().parent
U=Z.parent
ROOT=U.parents[1]
K=ROOT/'.artifacts'/U.name/Z.name
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
def call(path,*fields):
    subprocess.run([sys.executable,'-u',str(path),*map(str,fields)],cwd=ROOT,check=True)
def save(dest,output):
    part=output.with_suffix('.partial')
    with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        files=list(dest.rglob('*.npz'))
        for f in sorted(files):
            if not f.with_suffix('.json').exists():continue
            for p in [f,f.with_suffix('.json')]:z.write(p,p.relative_to(dest))
    part.replace(output)
def main(a):
    folder=K/('dev' if a.group=='dev' else 'results/'+a.group)
    if not (K.parent/'temp/bps.npz').exists():
        subprocess.run([sys.executable,'-B','-c','import ports;ports.make_bps()'],cwd=U,check=True)
    ids=[int(i) for i in a.ids.split(',')]
    if a.group=='dev':
        for i in ids:
            call(Z/'develop.py',a.backend,i,a.variants,'--trials',a.trials)
            save(folder,a.output)
        return
    plan=json.loads((Z/'evidence/decision.json').read_text())
    keys=plan['arms'][a.group]
    t0=time.perf_counter()
    consumed=0.
    for i in ids:
        for db in ([70] if a.group=='stress' else [70,80]):
            d=(int(db==80)+i)%len(keys)
            for arm in keys[d:]+keys[:d]:
                if a.backend=='mps':
                    while True:
                        if (K/'control/stop_local').exists():return
                        if int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))==1 and (time.perf_counter()-t0)*a.fraction>=consumed:break
                        time.sleep(6.)
                print('started',a.group,i,db,arm,flush=True)
                tic=time.perf_counter()
                cpu=os.times()
                call(Z/'measure.py',a.group,i,db,arm,a.backend)
                took=time.perf_counter()-tic
                q=os.times()
                consumed+=q.children_user+q.children_system-cpu.children_user-cpu.children_system
                matches=[]
                for dest in folder.glob(f'*_{db}_{arm}.json'):
                    info=json.loads(dest.read_text())
                    if info['idx']==i:matches.append((dest,info))
                assert len(matches)==1
                dest,meta=matches[0]
                if 'dispatch_s' not in meta:
                    meta['dispatch_s']=took
                    meta['dispatch_cpu_s']=q.children_user+q.children_system-cpu.children_user-cpu.children_system
                    part=dest.with_suffix('.part')
                    part.write_text(json.dumps(meta,indent=2))
                    part.replace(dest)
                print('closed',a.group,i,db,arm,round(took,5),flush=True)
                save(folder,a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=('old','new','stress','dev'))
    p.add_argument('backend',choices=('mps','cuda','cpu'))
    p.add_argument('ids')
    p.add_argument('output',type=Path)
    p.add_argument('--fraction',type=float,default=.30)
    p.add_argument('--trials',type=int,default=7)
    p.add_argument('--variants',default='0-scaled,1-scaled')
    main(p.parse_args())
