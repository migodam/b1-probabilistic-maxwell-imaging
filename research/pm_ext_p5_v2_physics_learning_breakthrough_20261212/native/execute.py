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
    import physical as b
    b.setup(a.backend)
    for i in map(int,a.ids.split(',')):
        ypath=Y/'inputs/dev'/f'{i:04}.npz'
        with b.np.load(ypath) as z:
            assert set(z.files)=={'y','sigma','start'}
            y,sigma=b.frontend(z['y'],'A')[0],float(z['sigma'])
            z0=z['start']
        for strength in map(float,a.options.split(',')):
            name=f'val{i:02}_k{strength:g}'+('_repair' if a.repair else '')
            loc=folder/(name+'.npz')
            if loc.is_file() and loc.with_suffix('.json').is_file():continue
            begin=b.clock()
            eng=b.Fine(y,sigma,a.backend,b.identity_volume)
            state=b.state24(eng,z0)
            print('validation',name,a.backend,'start',round(b.fit(state,sigma),4),flush=True)
            arr,d=b.refine(eng,state,a.backend,b.prior('learned'),10 if a.repair else strength,a.steps,all_points=True,curvature=strength if a.repair else 0.)
            d.update(curvature=strength if a.repair else 0.,idx=i,hardware=b.system(a.backend),start_fit=b.fit(state,sigma),strength=10 if a.repair else strength,job_s=b.clock()-begin,
                     pde=max(q['error'] for q in eng.audit))
            b.write_npz(loc,**arr);b.write_json(loc.with_suffix('.json'),d)
            print('closed',name,round(d['job_s'],3),[(q['accept'],round(q['dual_s'],3),q['newton'],round(q['alpha'],4)) for q in d['trials']],flush=True)
            save(folder,a.output)
def formal(a,folder):
    if not (Y.parent/'temp/bps.npz').is_file():
        subprocess.run([sys.executable,'-B','-c','import ports;ports.make_bps()'],check=True,cwd=U)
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
                subprocess.run([sys.executable,'-u','-B',str(X/'online.py'),a.group,str(i),str(db),arm,a.backend],check=True,cwd=ROOT)
                duration=time.perf_counter()-t;v=os.times()
                rec=json.loads(path.read_text())
                rec.update(dispatch_s=duration,dispatch_cpu_s=v.children_user+v.children_system-u.children_user-u.children_system)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(path)
                print('closed',key,round(duration,4),flush=True)
                save(folder,a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['dev','old','new','stress','offset'])
    p.add_argument('backend',choices=['cpu','cuda'])
    p.add_argument('ids')
    p.add_argument('output',type=Path)
    p.add_argument('--options',default='2,10,50')
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--repair',action='store_true')
    p.add_argument('--only',default='')
    a=p.parse_args()
    dest=Y/('dev' if a.group=='dev' else 'results/'+a.group)
    dest.mkdir(exist_ok=True,parents=True)
    (development if a.group=='dev' else formal)(a,dest)
