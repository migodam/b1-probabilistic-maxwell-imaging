"""Dedicated Colab entry points. No scorer or held observations are imported."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,traceback,zipfile
from inverse import *
OUT=HERE/'official'
ORDER=('Port-Cayley','LM','Cayley','Port-CIE','Soft-CIE','Native','FFT-CIE-I','FFT-air')
assert set(ORDER)==set(ARMS)
JOBS=tuple((t,a) for i,a in enumerate(ORDER) for t in (TARGETS if i%2==0 else TARGETS[::-1]))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(verify=True):
    data={}
    for key in ('inputs','code'):
        mf=json.loads((HERE/f'{key}.json').read_text())
        if verify:
            for name,want in mf.items():assert digest(HERE/name)==want,name
        data[key]=mf
    return data
def environment():
    return dict(python=sys.version,cupy=cp.__version__,numpy=np.__version__,
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,clocks.gr',
                                             '--format=csv'],text=True).strip())
def seal(p,label,names):
    save_json(p/f'{label}.json',{n:digest(p/n) for n in names})
def checkseal(path):
    for name,want in json.loads(path.read_text()).items():
        assert digest(path.parent/name)==want
def fit(t,a):
    path=OUT/t/a
    path.mkdir(parents=True,exist_ok=True)
    if (path/'fit_seal.json').is_file():
        checkseal(path/'fit_seal.json')
        print(t,a,'already sealed');return
    header=inputs();header['device']=environment()
    start=time.time()
    run=Run(t,a,Settings())
    try:
        reason=run.optimize()
    except Limit:
        reason='limit'
    except (ArithmeticError,FloatingPointError):
        reason='solver_failure'
        run.event(24,'failure',reason=traceback.format_exc())
    run.finish(path,reason)
    header['start_unix']=start
    header['write_finished_unix']=time.time()
    save_json(path/'manifest.json',header)
    names=['manifest.json','sealed.npz','residuals.json','receipt.json']
    if (path/'aux.npz').exists():names.append('aux.npz')
    seal(path,'fit_seal',names)
def all_sealed():
    check={}
    for t,a in JOBS:
        f=OUT/t/a/'fit_seal.json'
        checkseal(f);check[t+'/'+a]=digest(f)
    save_json(OUT/'all_fits.json',check)
def materials(t):
    cases={}
    for a in ARMS:
        root=OUT/t/a
        rec=json.loads((root/'receipt.json').read_text())
        with np.load(root/'sealed.npz') as z:
            cases[a]=(rec['best']['id'],z['chi'])
            if a in ('LM','Port-Cayley','Port-CIE'):
                eligible=[e for e in rec['history'] if e['n']==24 and e.get('accepted')]
                for j in (0,3,6,12,20):
                    if j<len(eligible):
                        i=eligible[j]['id']
                        if i!=rec['best']['id']:
                            cases[a+f'@{j}']=(i,z['proposals'][i])
            elif a.startswith('FFT-'):
                # Fixed early and last completed audits, even when rejected; diagnostic only.
                candidates=[e for e in rec['history'] if e['n']==24 and e['event']=='trial' and e.get('eligible')]
                for ev in candidates[:2]+candidates[-1:]:
                    if ev['id']!=rec['best']['id']:
                        cases[a+f"@trial{ev['step']}"]=(ev['id'],z['proposals'][ev['id']])
    return cases
def batch_predict(t):
    all_sealed()
    cal=Calibration.load(DATA/'calibration.json')
    keys=request_packet(t)
    pending={}
    for name,(idx,chi) in materials(t).items():
        root=OUT/t/name
        root.mkdir(exist_ok=True)
        if (root/'readout_seal.json').is_file():
            checkseal(root/'readout_seal.json');continue
        x=cp.asarray(chi.ravel(),'f')
        pending[name]=Obj(x=x,i=idx,sel=active(x),logs=[],out={k:np.empty(len(keys),complex) for k in
                         ('physical','noleak','waveform')})
    if not pending:return
    plans={}
    for f,ix in split(keys).items():
        tic=clock();k=keys[ix];pp=k.copy();pp[:,-1]=0
        union,inverse=np.unique(np.r_[k,pp],axis=0,return_inverse=True)
        b=Experiment(cal,24,union,Green(24,f,plans))
        sync();setup=clock()-tic
        for name,o in pending.items():
            tic=clock()
            s=b.audit(o.x,o.sel)
            raw=host(s.pred[b.ix])*b.scale
            u,v=np.split(raw[inverse.ravel()],2)
            o.out['physical'][ix]=u
            o.out['noleak'][ix]=b.cal.map_wave(u,k[:,-1])
            o.out['waveform'][ix]=b.cal.map_wave(u,k[:,-1],v)
            o.logs.append(dict(f=f,kind=s.kind,res=s.res.tolist(),shared_setup=setup,
                               seconds=clock()-tic))
        print('readout',t,f,len(pending),sum(v.logs[-1]['seconds'] for v in pending.values()),flush=True)
    for name,o in pending.items():
        root=OUT/t/name
        np.savez_compressed(root/'prediction.npz',keys=keys,**o.out)
        save_json(root/'readout.json',dict(id=o.i,names=list(pending),frequencies=o.logs))
        seal(root,'readout_seal',['prediction.npz','readout.json'])

def verify_physics(t):
    """Paired solver calibration on identical sealed materials."""
    all_sealed()
    rows=[]
    with np.load(OUT/t/'Port-Cayley'/'sealed.npz') as z:x=cp.asarray(z['chi'].ravel())
    idx=active(x)
    if not 0<len(idx)<=DENSE:raise ValueError('Expected dynamic dense candidate for diagnostic')
    b=train(t,24,[4000,6000,7250])
    for l in b:
        for k in range(2):
            t0=clock()
            direct=l.audit(x,idx)
            sync();td=clock()-t0
            t0=clock()
            full=l.audit(x,idx,force_fft=True)
            sync();tf=clock()-t0
            rows.append(dict(target=t,trial=k,f=l.f,nonzero=len(idx),LU_s=td,FFT_s=tf,
                        LU_res=float(direct.res.max()),FFT_res=float(full.res.max()),
                        rel=norm(direct.pred-full.pred)/norm(full.pred)))
            print(rows[-1])
    save_json(OUT/t/'physical_control.json',rows)
def zip_file(name,paths):
    tmp=HERE/(name+'.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for p in paths:
            if p.is_dir():
                for f in sorted(p.rglob('*')):
                    if f.is_file() and f.suffix in ('.npz','.json','.log'):archive.write(f,f.relative_to(HERE))
            else:archive.write(p,p.relative_to(HERE))
    tmp.replace(HERE/(name+'.zip'))
def call(stage,*args):
    command=[sys.executable,'-u',str(HERE/'campaign.py'),stage,*args]
    name='_'.join([stage,*args])
    print('enter',name,time.time(),flush=True)
    log=OUT/(name+'.log')
    t0=clock()
    with log.open('a') as w:
        job=subprocess.run(command,stdout=w,stderr=subprocess.STDOUT)
    print('exit',name,job.returncode,clock()-t0,flush=True)
    if job.returncode:print(log.read_text()[-1000:],flush=True)
    return job.returncode
def batch():
    OUT.mkdir(exist_ok=True)
    inputs()
    for t,a in JOBS:
        if not (OUT/t/a/'fit_seal.json').exists():
            if not call('fit',t,a):
                zip_file(t+'_'+a,[OUT/t/a,OUT/('fit_'+t+'_'+a+'.log')])
    all_sealed()
    for t in TARGETS:
        call('predict',t)
        call('diagnose',t)
        zip_file(t+'_finished',[OUT/t])
    zip_file('logs',[OUT/'all_fits.json',*sorted(OUT.glob('*.log'))])
    print('finished',time.time())
if __name__=='__main__':
    op=sys.argv[1]
    if op=='fit':fit(*sys.argv[2:4])
    elif op=='predict':batch_predict(sys.argv[2])
    elif op=='diagnose':verify_physics(sys.argv[2])
    elif op=='all':batch()
    else:raise ValueError(op)

