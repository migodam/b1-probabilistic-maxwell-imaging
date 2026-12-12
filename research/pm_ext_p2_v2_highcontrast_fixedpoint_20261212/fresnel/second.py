"""Predeclared gradient-prior extension. Uses no measured TP or other withheld values."""
import dataclasses
import campaign as first
from campaign import *
HROOT=OUT/'h1'
DEV=OUT/'pilotF'
FINE=OUT/'48'
ORDER2=('Port-CIE','Soft-CIE','LM','Cayley','Port-Cayley')
SCALES=(.015,.05,.15)
FINE_ARMS=('LM','Port-CIE','Port-Cayley')
def headers():
    meta=inputs()
    ext=json.loads((HERE/'addon.json').read_text())
    for f,want in ext.items():assert digest(HERE/f)==want
    return dict(**meta,addon=ext,device=environment())
def root_dev(t,c):return DEV/t/str(c)
def hseal():
    for t in TARGETS:
        for a in ORDER2:checkseal(HROOT/t/a/'fit_seal.json')
class SmoothRun(Run):
    def lm(self,b,x,arm,steps,deadline):
        if b[0].n==24:
            c=self.coefficient
            coarse=[e for e in self.history if e['n']==12 and e.get('accepted')][-1]['fit']
            z=x.reshape((24,)*3)
            roughness=float(sum(power(cp.diff(z,axis=k)) for k in range(3)))
            factor=c*coarse**2/max(roughness,1e-12)
            self.opt=dataclasses.replace(self.opt,smooth=self.opt.smooth+factor*len(x))
            self.event(24,'h1',c=c,coarse_rel=coarse,initial_gradient_energy=roughness,
                       h1_added=factor,final_smooth=self.opt.smooth)
        return super().lm(b,x,arm,steps,deadline)
def solve(t,a,stage):
    development=stage!='fit2'
    if development:
        c=float(stage)
        assert c in SCALES and a=='Port-Cayley'
        cfg=Settings(budget=100.,fine=16,dev_hold=3)
        path=root_dev(t,c)
    else:
        c=json.loads((HROOT/'chosen.json').read_text())['coefficient']
        cfg=Settings()
        path=HROOT/t/a
    if (path/'fit_seal.json').exists():checkseal(path/'fit_seal.json');return
    path.mkdir(exist_ok=True,parents=True)
    header=headers()
    header.update(start_unix=time.time(),scale=c)
    r=SmoothRun(t,a,cfg)
    r.coefficient=c
    try:stop=r.optimize()
    except Limit:stop='limit'
    except (ArithmeticError,FloatingPointError):
        stop='solver_failure'
        r.event(24,'failure',reason=traceback.format_exc())
    r.finish(path,stop)
    header.update(write_finished_unix=time.time())
    save_json(path/'manifest.json',header)
    seal(path,'fit_seal',['sealed.npz','receipt.json','residuals.json','manifest.json'])
def select():
    table=np.empty((len(SCALES),len(TARGETS)))
    refs={}
    for i,c in enumerate(SCALES):
        for j,t in enumerate(TARGETS):
            p=root_dev(t,c)
            checkseal(p/'fit_seal.json')
            r=json.loads((p/'receipt.json').read_text())
            assert r['options']['dev_hold']==3
            cv=next(x for x in r['dev'] if x['id']==r['best']['id'])
            assert cv['residual']<=TOL
            table[i,j]=cv['validation']
            refs[t+'/'+str(c)]=digest(p/'fit_seal.json')
    ratios=table/table.min(axis=0)
    maximum=ratios.max(axis=1)
    ok=np.flatnonzero(maximum<=1.03)
    use=int(ok[-1] if len(ok) else np.flatnonzero(maximum==maximum.min())[-1])
    chosen=dict(coefficient=SCALES[use],grid=SCALES,errors=table.tolist(),relative=ratios.tolist(),
                worst=maximum.tolist(),training_receipts=refs)
    marker=HROOT/'chosen.json'
    if marker.exists():assert chosen['coefficient']==json.loads(marker.read_text())['coefficient']
    else:save_json(marker,chosen)
    print('chosen',chosen,flush=True)
def pred2(t):
    hseal()
    def candidates(target):
        result={}
        for a in ORDER2:
            p=HROOT/target/a
            r=json.loads((p/'receipt.json').read_text())
            with np.load(p/'sealed.npz') as z:result[a]=(r['best']['id'],z['chi'])
        return result
    # Reuse the exact readout loop in a separate process. Keep all new output in h1/.
    first.OUT=HROOT;first.all_sealed=hseal;first.materials=candidates
    first.batch_predict(t)
def fine(t):
    from gpu_backend import FrequencyBackends
    from fresnel_dbim import FresnelDBIM,save_predictions
    all_sealed();hseal()
    cal=Calibration.load(DATA/'calibration.json')
    keys=request_packet(t)
    keys=keys[(keys[:,0]>=7500)&(keys[:,4]==1)]
    assert len(keys)==6561 and np.array_equal(np.unique(keys[:,0]),[7500,7750,8000])
    for stage,folder in [('first',OUT),('h1',HROOT)]:
        for a in FINE_ARMS:
            path=FINE/stage/t/a
            if (path/'fine_seal.json').exists():checkseal(path/'fine_seal.json');continue
            path.mkdir(exist_ok=True,parents=True)
            p=folder/t/a
            checkseal(p/'readout_seal.json')
            with np.load(p/'sealed.npz') as z:x=z['chi']
            sync();start=clock()
            for ax in range(3):x=np.repeat(x,2,axis=ax)
            material=np.stack((x,np.zeros_like(x)))
            factory=FrequencyBackends(width=8,method='jacobi_bicgstab',warm_ports=False,
                                      residual_refinement=True)
            model=FresnelDBIM(cal.geometry(48,SIDE),cal,factory,xp=cp,reciprocal=True)
            wave,meta=model.predict(material,keys)
            sync();elapsed=clock()-start
            save_predictions(path/'prediction.npz',keys,wave)
            save_json(path/'receipt.json',dict(original=digest(p/'sealed.npz'),stage=stage,arm=a,
                        target=t,wall=elapsed,metadata=meta,
                        ledger={str(k[0]):obj.stats() for k,obj in factory.all.items()}))
            seal(path,'fine_seal',['prediction.npz','receipt.json'])
            print('sealed 48',stage,t,a,elapsed,flush=True)
            del model,factory
            gc.collect();cp.get_default_memory_pool().free_all_blocks()
def call2(op,*args):
    label='_'.join([op,*map(str,args)])
    print('enter',label,time.time(),flush=True)
    log=HROOT/(label+'.log')
    start=clock()
    with log.open('a') as stream:
        run=subprocess.run([sys.executable,'-u',str(HERE/'second.py'),op,*map(str,args)],
                           stderr=subprocess.STDOUT,stdout=stream)
    print('exit',label,run.returncode,clock()-start,flush=True)
    if run.returncode:print(log.read_text()[-1200:],flush=True)
    return run.returncode
def series():
    headers()
    all_sealed()
    HROOT.mkdir(exist_ok=True)
    for t in TARGETS:
        for a in ARMS:checkseal(OUT/t/a/'readout_seal.json')
    for i,c in enumerate(SCALES):
        for t in (TARGETS if i%2==0 else TARGETS[::-1]):
            if not (root_dev(t,c)/'fit_seal.json').exists():call2('dev2',t,'Port-Cayley',c)
    select()
    zip_file('pilotF',[DEV,HROOT/'chosen.json'])
    for i,a in enumerate(ORDER2):
        for t in (TARGETS if i%2==0 else TARGETS[::-1]):
            if not (HROOT/t/a/'fit_seal.json').exists():
                if call2('fit2',t,a)==0:zip_file('h1_'+t+'_'+a,[HROOT/t/a])
    hseal()
    for t in TARGETS:
        call2('pred2',t)
        zip_file('h1_'+t+'_finished',[HROOT/t])
    zip_file('extra_logs',[HROOT/'chosen.json',*sorted(HROOT.glob('*.log'))])
    for t in TARGETS:
        call2('fine',t)
        zip_file('fine_'+t,[FINE/'first'/t,FINE/'h1'/t,HROOT/('fine_'+t+'.log')])
    print('completed extra',time.time())
if __name__=='__main__':
    op=sys.argv[1]
    if op=='dev2':solve(*sys.argv[2:5])
    elif op=='fit2':solve(sys.argv[2],sys.argv[3],op)
    elif op=='pred2':pred2(sys.argv[2])
    elif op=='fine':fine(sys.argv[2])
    elif op=='all':series()
    else:raise ValueError(op)

