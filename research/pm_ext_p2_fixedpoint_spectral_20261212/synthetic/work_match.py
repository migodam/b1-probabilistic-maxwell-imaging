"""Fixed auxiliary step four. Never eligible for the main timed ranking."""
from invert import *

class Done(Exception):
    pass

class Replay(Solve):
    def audit(self):
        v = super().audit()
        if len(self.xs)==5:
            raise Done
        return v

def fixed(args):
    root,target = args
    out = root/'synthetic'
    with np.load(root/'acquisition'/'legal'/'design.npz') as cfg:
        gamma = cfg['gamma']
    t = clock()
    pred = [Fixture(GRID,f,held=True) for f in FREQUENCIES]
    setup = clock()-t
    for method in METHODS[1:]:
        tag = target+'_'+method
        dest = out/'step4'/(tag+'.npz')
        if dest.exists():
            continue
        receipt = json.loads((out/'runs'/(tag+'.json')).read_text())
        with np.load(out/'runs'/(tag+'.npz')) as f:
            tr = f['trajectory']
        found = [a for a in receipt['audits'] if a['index']==4 and 'objective' in a]
        replay_s = replay_cpu = replay_mvp = gap = 0
        if found:
            ref = found[0]
            origin = 'within' if ref['eligible'] else 'late'
            x = tr[4]
        else:
            origin = 'replayed'
            trial = Replay(root,target,method,1e6)
            try:
                trial.run()
            except Done:
                pass
            assert len(trial.xs)==5
            replay_s = trial.sec()
            replay_cpu = cpu()-trial.c
            replay_mvp = ledger_sum(trial.fx)['green_apply_rhs']
            ref = trial.audits[-1]
            assert ref['index']==4 and 'objective' in ref
            overlap = min(len(tr),len(trial.xs))
            gap = float(norm(tr[:overlap]-trial.xs[:overlap])/norm(tr[:overlap]))
            assert gap < 3e-5
            x = trial.xs[-1]
        start = cpu()
        sf,h1,h2,res,secs,mvp = estimate(x,pred,gamma)
        write_npz(dest,x=x.reshape((GRID,)*3),h1=h1,h2=h2,fit_s=sf,max_residual=res,
                  seconds=secs,cpu_seconds=cpu()-start,setup_per_arm=setup/4,mvp=mvp,
                  objective=ref['objective'],train_delta=ref['train_delta'],audit_s=ref['seconds'],
                  origin=origin,replay_s=replay_s,replay_cpu=replay_cpu,replay_mvp=replay_mvp,
                  repeated_relative_error=gap)
        print('step4',tag,origin,round(secs,3),res,flush=True)

def seal4(root):
    out = root/'synthetic'
    expected = [t+'_'+m for t in CASES for m in METHODS[1:]]
    for tag in expected:
        with np.load(out/'step4'/(tag+'.npz')) as d:
            assert d['h1'].shape == (4,24,2,4) and d['h2'].shape == (24,4,4)
            assert np.isfinite(d['h1']).all() and np.isfinite(d['h2']).all()
            assert float(d['max_residual']) < 1e-5
    write_json(out/'sealed_step4.json',dict(complete=True,files=expected,step=4))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--cases',nargs='+',default=CASES,choices=CASES)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seal',action='store_true')
    p.add_argument('--main-first',action='store_true')
    a=p.parse_args()
    if a.seal:
        seal4(a.root)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            if a.main_first:
                list(pool.map(predict_one,[(a.root,t,CAP) for t in a.cases]))
            list(pool.map(fixed,[(a.root,t) for t in a.cases]))
