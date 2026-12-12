"""GPU batch driver. Each formal arm has its own process, state, budget and forecasts."""
from pathlib import Path
import argparse,json,os,sys,subprocess,time,zipfile
for k in ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
X=Path(__file__).resolve().parent
U=X.parent
ROOT=U.parents[1]
Y=ROOT/'.artifacts'/U.name/X.name
def save(folder,target):
    tmp=target.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(folder.glob('*.json')):
            q=p.with_suffix('.npz')
            if q.is_file():
                z.write(p,p.name);z.write(q,q.name)
    tmp.replace(target)
def development(a,folder):
    import online
    online.setup('cuda')
    t=time.perf_counter()
    if not (Y.parent/'temp/bps.npz').is_file():online.make_bps()
    print('BPS_precompute_s',time.perf_counter()-t,flush=True)
    print('start development',flush=True)
    for i in map(int,a.ids.split(',')):
        t=time.perf_counter()
        online.run('dev',i,0,'A')
        print('closed dev',i,time.perf_counter()-t,flush=True)
        save(folder,a.output)
def formal(a,folder):
    if not (Y.parent/'temp/bps.npz').is_file():
        t0=time.perf_counter()
        subprocess.run([sys.executable,'-B','-c','import ports;ports.make_bps()'],check=True,cwd=U)
        print('BPS_precompute_s',time.perf_counter()-t0,flush=True)
    t0=time.perf_counter()
    subprocess.run([sys.executable,'-B',str(X/'fixture_bank.py')],check=True,cwd=U)
    print('bank_wall_s',time.perf_counter()-t0,flush=True)
    plan=json.loads((X/'evidence/lock.json').read_text())
    arms=plan['arms'][a.group]
    chosen=a.only.split(',') if a.only else arms
    assert set(chosen)<=set(arms)
    for i in map(int,a.ids.split(',')):
        for db in ([70] if a.group=='stress' else [70,80]):
            k=(i+(db==80))%len(arms)
            for arm in arms[k:]+arms[:k]:
                if arm not in chosen:continue
                key=f'{a.group}{i:02d}_{db}_{arm}'
                path=folder/(key+'.json')
                if path.is_file() and 'dispatch_s' in json.loads(path.read_text()):continue
                print('start',key,flush=True)
                t=time.perf_counter();u=os.times()
                subprocess.run([sys.executable,'-u','-B',str(X/'online.py'),a.group,str(i),str(db),arm],check=True,cwd=ROOT)
                duration=time.perf_counter()-t;v=os.times()
                rec=json.loads(path.read_text())
                rec.update(dispatch_s=duration,dispatch_cpu_s=v.children_user+v.children_system-u.children_user-u.children_system)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(path)
                print('closed',key,round(duration,4),flush=True)
                save(folder,a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['dev','old','new','stress','offset','seam'])
    p.add_argument('backend',choices=['cpu','cuda'])
    p.add_argument('ids')
    p.add_argument('output',type=Path)
    p.add_argument('--only',default='')
    a=p.parse_args()
    dest=Y/('dev' if a.group=='dev' else 'results/'+a.group)
    dest.mkdir(exist_ok=True,parents=True)
    (development if a.group=='dev' else formal)(a,dest)
