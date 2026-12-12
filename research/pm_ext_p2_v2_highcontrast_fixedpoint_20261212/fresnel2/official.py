"""Formal GPU campaign. Selection by original PP audits only."""
from protocol import *
import campaign
from selection import points,variant,CORE,ORDER,ARMS
def checked(t,a):
    p=OUT/t/a
    checkseal(p/'fit_seal.json')
    r=json.loads((p/'receipt.json').read_text())
    assert r['best']['id']>=0 and r['best']['wall']<210 and not r['options'].get('pilot')
    return p,r
def complete():
    state={}
    for t in TARGETS:
        for a in ARMS:
            p,r=checked(t,a)
            state[t+'/'+a]=digest(p/'fit_seal.json')
    save_json(OUT/'seals.json',state)
def solve(t,a):
    scale=choose()['scale']
    spec=variant(a,scale)
    arm=spec.pop('arm')
    fit(OUT/t/a,t,arm,Opt(**spec,fine=16),'official',a)
def endpoints(t):
    def mats(t):
        values={}
        for a in ARMS:
            p,r=checked(t,a)
            with np.load(p/'sealed.npz') as z:values[a]=(r['best']['id'],z['chi'])
        return values
    campaign.materials=mats
    campaign.all_sealed=complete
    campaign.batch_predict(t)
def trace(t):
    dest=OUT/'trace'/t
    if (dest/'trace_seal.json').exists():checkseal(dest/'trace_seal.json');return
    complete()
    dest.mkdir(parents=True,exist_ok=True)
    rows=list(points(OUT,t))
    keys=request_packet(t)
    keys=keys[(keys[:,0]>=7500)&(keys[:,4]==1)]
    assert len(keys)==6561 and np.array_equal(np.unique(keys[:,0]),[7500,7750,8000])
    cal=Calibration.load(DATA/'calibration.json')
    live={};waves=np.empty((len(rows),len(keys)),np.complex128)
    residuals=np.empty((len(rows),3,36))
    tic0=clock()
    for i,r in enumerate(rows):
        p=OUT/t/r['arm']
        checkseal(p/'fit_seal.json');checkseal(p/'readout_seal.json')
        r['material_hash']=digest(p/'sealed.npz')
        r['seconds']=0.
        with np.load(p/'sealed.npz') as z:x=cp.asarray(z['proposals'][r['id']].ravel(),'f')
        live[i]=(x,active(x))
    plans={};setups=[]
    for fidx,(f,ix) in enumerate(split(keys).items()):
        tic=clock()
        k=keys[ix];pp=k.copy();pp[:,4]=0
        union,inv=np.unique(np.r_[k,pp],axis=0,return_inverse=True)
        model=Experiment(cal,24,union,Green(24,f,plans))
        sync();setups.append(clock()-tic)
        for i,(x,idx) in live.items():
            tic=clock()
            s=model.audit(x,idx)
            raw=host(s.pred[model.ix])*model.scale
            u,v=np.split(raw[inv.ravel()],2)
            waves[i,ix]=model.cal.map_wave(u,k[:,4],v)
            residuals[i,fidx]=s.res
            sync();rows[i]['seconds']+=clock()-tic
        print(t,f,len(rows),float(np.max(residuals[:,fidx])),flush=True)
    np.savez_compressed(dest/'trace.npz',keys=keys,wave=waves,residuals=residuals)
    save_json(dest/'trace.json',dict(checkpoints=rows,setup=setups,elapsed=clock()-tic0,code=digest(Path(__file__))))
    seal(dest,'trace_seal',['trace.json','trace.npz'])
def transfer(t):
    """Ensure PP validation scores can be re-evaluated independently of the objective."""
    p=OUT/'pilot_replay'/t
    p.mkdir(parents=True,exist_ok=True)
    if (p/'pilot_seal.json').is_file():checkseal(p/'pilot_seal.json');return
    tic=clock()
    b=train(t,24,FIT_MHZ)
    waves=[];res=[]
    for c in GRID:
        r=folder(t,c)
        checkseal(r/'fit_seal.json')
        with np.load(r/'sealed.npz') as z:x=cp.asarray(z['chi'].ravel(),'f')
        st=states_audit(b,x,'native',Settings(),lambda:None,False)
        waves.append(st.waves);res.append(st.residuals)
        print(t,c,st.info['resmax'],flush=True)
    np.savez_compressed(p/'audit.npz',wave=np.asarray(waves),res=np.asarray(res))
    save_json(p/'audit.json',dict(grid=GRID,target=t,elapsed=clock()-tic))
    seal(p,'pilot_seal',['audit.npz','audit.json'])

def fine(t):
    from gpu_backend import FrequencyBackends
    from fresnel_dbim import FresnelDBIM,save_predictions
    complete()
    cal=Calibration.load(DATA/'calibration.json')
    keys=request_packet(t)
    keys=keys[(keys[:,0]>=7500)&(keys[:,4]==1)]
    assert len(keys)==6561 and np.array_equal(np.unique(keys[:,0]),[7500,7750,8000])
    for a in CORE:
        path=OUT/'48'/t/a
        if (path/'fine_seal.json').exists():checkseal(path/'fine_seal.json');continue
        path.mkdir(exist_ok=True,parents=True)
        p=OUT/t/a
        checkseal(p/'readout_seal.json')
        with np.load(p/'sealed.npz') as z:x=z['chi']
        sync();start=clock()
        for ax in range(3):x=np.repeat(x,2,axis=ax)
        material=np.stack((x,np.zeros_like(x)))
        factory=FrequencyBackends(width=8,method='jacobi_bicgstab',warm_ports=False,residual_refinement=True)
        model=FresnelDBIM(cal.geometry(48,SIDE),cal,factory,xp=cp,reciprocal=True)
        wave,meta=model.predict(material,keys)
        sync();elapsed=clock()-start
        save_predictions(path/'prediction.npz',keys,wave)
        save_json(path/'receipt.json',dict(original=digest(p/'sealed.npz'),arm=a,
                  target=t,wall=elapsed,metadata=meta,ledger={str(k[0]):v.stats() for k,v in factory.all.items()}))
        seal(path,'fine_seal',['prediction.npz','receipt.json'])
        print('sealed 48',t,a,elapsed,flush=True)
        del model,factory
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
def study():
    verify('official')
    assert json.loads((PILOT/'choice.json').read_text())==json.loads(json.dumps(choose()))
    for t in TARGETS:checked(t,'Native')
    for i,a in enumerate(ORDER):
        for t in (TARGETS if i%2==0 else TARGETS[::-1]):
            p=OUT/t/a
            if not (p/'fit_seal.json').exists():call_job(OUT,'official.py','solve',t,a)
            _,r=checked(t,a)
            if r['stop'] in ('numerical_failure','initial_failure'):raise RuntimeError(r['history'][-1])
            zip_file(t+'_'+a,[p,OUT/('solve_'+t+'_'+a+'.log')])
    complete()
    for t in TARGETS:
        call_job(OUT,'official.py','endpoints',t,'all')
        zip_file('results_'+t,[OUT/t])
    for t in TARGETS:
        call_job(OUT,'official.py','trace',t,'all')
        zip_file('trace_'+t,[OUT/'trace'/t])
    for t in TARGETS:call_job(OUT,'official.py','transfer',t,'all')
    zip_file('ledger',[OUT/'seals.json',OUT/'pilot_replay',*sorted(OUT.glob('*.log'))])
    for t in TARGETS:
        call_job(OUT,'official.py','fine',t,'all')
        zip_file('fine_'+t,[OUT/'48'/t,OUT/('fine_'+t+'_all.log')])
    print('all complete',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:study()
    else:
        _,op,t,a=sys.argv
        if op=='solve':solve(t,a)
        elif op=='endpoints':endpoints(t)
        elif op=='trace':trace(t)
        elif op=='transfer':transfer(t)
        elif op=='fine':fine(t)
        else:raise ValueError(op)
