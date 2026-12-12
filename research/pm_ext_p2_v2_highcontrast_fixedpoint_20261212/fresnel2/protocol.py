"""GPU-only thermal ledger for the legal PP development and the locked comparison."""
from prior2 import *
PILOT=HERE/'pilot'
GRID=(.8,1.,1.25)
def folder(t,c):
    return PILOT/t/str(c)
def fit(p,t,arm,config,stage,variant):
    p.mkdir(exist_ok=True,parents=True)
    if (p/'fit_seal.json').exists():checkseal(p/'fit_seal.json');return
    cfg=dict(hashes=verify(stage),device=environment(),step=stage,variant=variant,start=time.time())
    r=Adaptive(t,arm,config)
    try:stop=r.optimize()
    except (ArithmeticError,FloatingPointError):
        stop='numerical_failure'
        r.event(24,'failure',reason=traceback.format_exc())
    except Limit:stop='limit'
    r.finish(p,stop)
    cfg.update(end=time.time())
    save_json(p/'manifest.json',cfg)
    seal(p,'fit_seal',['manifest.json','sealed.npz','receipt.json','residuals.json'])
def call_job(path,script,op,t,a):
    name=op+'_'+t+'_'+a
    log=path/(name+'.log')
    tic=clock()
    print('start',name,time.time(),flush=True)
    with log.open('a') as stream:
        result=subprocess.run([sys.executable,'-u',script,op,t,a],stdout=stream,stderr=subprocess.STDOUT)
    print('end',name,result.returncode,clock()-tic,flush=True)
    if result.returncode:raise RuntimeError(log.read_text()[-1400:])
def choose():
    scores=np.empty((len(GRID),len(TARGETS)))
    refs={}
    for i,c in enumerate(GRID):
        for h,t in enumerate(TARGETS):
            p=folder(t,c)
            checkseal(p/'fit_seal.json')
            r=json.loads((p/'receipt.json').read_text())
            assert r['options']['pilot'] and r['best']['wall']<130 and r['best']['phase']=='bounded'
            assert r['stop'] not in ('numerical_failure','initial_failure')
            scores[i,h]=r['best']['validation']
            refs[t+'/'+str(c)]=digest(p/'fit_seal.json')
    regret=(scores/scores.min(axis=0)).max(axis=1)
    acceptable=np.flatnonzero(regret<=1.03)
    index=acceptable[0] if len(acceptable) else np.argmin(regret)
    return dict(scale=GRID[index],grid=GRID,errors=scores.tolist(),max_ratio=regret.tolist(),refs=refs)
def pilot():
    verify('pilot')
    PILOT.mkdir(exist_ok=True)
    for i,c in enumerate(GRID):
        for t in (TARGETS if i%2==0 else TARGETS[::-1]):
            p=folder(t,c)
            if not (p/'fit_seal.json').exists():call_job(PILOT,'protocol.py','dev',t,str(c))
            checkseal(p/'fit_seal.json')
            r=json.loads((p/'receipt.json').read_text())
            print(t,c,r['stop'],r['best'].get('validation'),flush=True)
            if r['stop'] in ('numerical_failure','initial_failure'):raise RuntimeError(str(r['history'][-1]))
            zip_file('pilot_'+t+'_'+str(c),[p])
    choice=choose()
    save_json(PILOT/'choice.json',choice)
    print('choice',choice,flush=True)
    zip_file('pilot_done',[PILOT])
if __name__=='__main__':
    if len(sys.argv)==1:pilot()
    else:
        _,op,t,a=sys.argv
        assert op=='dev' and float(a) in GRID
        fit(folder(t,float(a)),t,'Port-Cayley',Opt(pilot=True,amplitude=float(a),budget=130.,fine=10),
            'pilot','primary')
