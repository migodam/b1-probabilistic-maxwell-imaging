"""Five process-CPU seconds and diagnostic fourth proposals. No offline reads."""
from invert import *
CPU_CAP = 5.

class Replay(Solve):
    def check(self):
        if cpu()-self.c >= CPU_CAP and any(a['index']==4 for a in self.audits):
            raise EndBudget

    def execute(self):
        self.t,self.c = clock(),cpu()
        self.fx = [Fixture(GRID,f) for f in FIT_FREQS]
        self.obj = MaterialObjective(self.fx,'pm_one_stage',self.gamma,self.wave,self.sigma,None)
        self.setup_s = self.sec()
        try:
            self.save(self.x0,dict(step=0,stage=0))
            initial = self.audit()
            why = self.dbim(initial) if self.method=='DBIM-LM' else self.auxiliary()
        except EndBudget:
            why = 'reached_CPU_and_step4'
        return (np.array(self.xs),
                dict(seconds=self.sec(),cpu_seconds=cpu()-self.c,stop=why,setup_s=self.setup_s,
                     target=self.target,method=self.method,history=self.history,
                     audits=self.audits,mvp=ledger_sum(self.fx)['green_apply_rhs'],**self.extra))

def run_case(args):
    root,target = args
    out = root/'synthetic'
    with np.load(root/'acquisition'/'legal'/'design.npz') as cfg:
        gamma = cfg['gamma']
    start = clock()
    pred = [Fixture(GRID,f,held=True) for f in FREQUENCIES]
    setup = clock()-start
    i = CASES.index(target)%len(METHODS)
    for method in METHODS[i:]+METHODS[:i]:
        tag = target+'_'+method
        wall = json.loads((out/'runs'/(tag+'.json')).read_text())
        with np.load(out/'runs'/(tag+'.npz')) as f:
            original = f['trajectory']
        d = out/'replay'
        if (d/(tag+'.json')).exists():
            r = json.loads((d/(tag+'.json')).read_text())
            with np.load(d/(tag+'.npz')) as z:
                tr = z['trajectory']
        else:
            have = wall['cpu_seconds']>=CPU_CAP and any(a['index']==4 and 'objective' in a
                                                         for a in wall['audits'])
            if have:
                tr,r = original,wall
                gap=0.
            else:
                trial = Replay(root,target,method,1e6)
                tr,r = trial.execute()
                overlap = min(len(tr),len(original))
                gap = float(norm(original[:overlap]-tr[:overlap])/norm(original[:overlap]))
                assert gap < 3e-5, (tag,gap)
                assert r['cpu_seconds']>=CPU_CAP and len(tr)>=5
            for a in r['audits']:
                a['eligible'] = a['cpu_seconds']<=CPU_CAP and 'objective' in a
                if 'objective' in a:
                    a['status'] = 'verified' if a['eligible'] else 'late'
            chosen = min([a for a in r['audits'] if a['eligible']],key=lambda a:a['objective'])
            r.update(cpu_budget=CPU_CAP,origin='wall_trace' if have else 'replayed',
                     selected=chosen['index'],objective=chosen['objective'],prefix_relative=gap)
            r.pop('budget',None)
            write_npz(d/(tag+'.npz'),trajectory=tr)
            write_json(d/(tag+'.json'),r)
            print('CPU',tag,r['origin'],int(r['selected']),round(r['cpu_seconds'],3),gap,flush=True)

        def forecast(path,x,**meta):
            if path.exists():
                with np.load(path) as old:
                    assert np.allclose(old['x'].ravel(),x,rtol=1e-5,atol=1e-6)
                return
            x = x.reshape((GRID,)*3)
            for folder in ('predictions','step4'):
                source = out/folder/(tag+'.npz')
                if source.exists():
                    with np.load(source) as p:
                        if np.array_equal(p['x'],x):
                            write_npz(path,x=x,h1=p['h1'],h2=p['h2'],fit_s=p['fit_s'],
                                      max_residual=p['max_residual'],seconds=0.,cpu_seconds=0.,
                                      setup_per_arm=0.,mvp=0,reuse=folder,**meta)
                            print('reuse',tag,folder,path.parent.name,flush=True)
                            return
            begin = cpu()
            sf,h1,h2,res,seconds,mvp = estimate(x,pred,gamma)
            write_npz(path,x=x,h1=h1,h2=h2,fit_s=sf,max_residual=res,seconds=seconds,
                      cpu_seconds=cpu()-begin,setup_per_arm=setup/10,mvp=mvp,reuse='none',**meta)
            print(path.parent.name,tag,round(seconds,3),res,flush=True)

        a4 = next(a for a in r['audits'] if a['index']==4)
        forecast(out/'step4'/(tag+'.npz'),tr[4],objective=a4['objective'],train_delta=a4['train_delta'],
                 origin=r['origin'],audit_s=a4['seconds'],replay_s=r['seconds'] if r['origin']=='replayed' else 0.,
                 replay_cpu=r['cpu_seconds'] if r['origin']=='replayed' else 0.,
                 replay_mvp=r['mvp'] if r['origin']=='replayed' else 0,
                 repeated_relative_error=r['prefix_relative'])
        forecast(out/'cpu5'/(tag+'.npz'),tr[r['selected']])

def seal_cpu(root):
    out = root/'synthetic'
    expected = [t+'_'+m for t in CASES for m in METHODS]
    for tag in expected:
        r = json.loads((out/'replay'/(tag+'.json')).read_text())
        assert r['cpu_seconds']>=CPU_CAP and r['prefix_relative']<3e-5
        ok = [a for a in r['audits'] if 'objective' in a and a['cpu_seconds']<=CPU_CAP]
        assert r['selected']==min(ok,key=lambda a:a['objective'])['index']
        with np.load(out/'replay'/(tag+'.npz')) as z:
            tr = z['trajectory']
        for folder,idx in [('cpu5',r['selected']),('step4',4)]:
            with np.load(out/folder/(tag+'.npz')) as p:
                assert np.allclose(tr[idx],p['x'].ravel(),rtol=1e-5,atol=1e-6)
                assert p['h1'].shape == (4,24,2,4) and p['h2'].shape == (24,4,4)
                assert np.isfinite(p['h1']).all() and np.isfinite(p['h2']).all()
                assert float(p['max_residual'])<1e-5
    for s in ('cpu5','step4'):
        write_json(out/f'sealed_{s}.json',dict(complete=True,files=expected,view=s))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--cases',nargs='+',default=CASES,choices=CASES)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seal',action='store_true')
    p.add_argument('--main-first',action='store_true')
    a=p.parse_args()
    if a.seal:
        seal_cpu(a.root)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            if a.main_first:
                list(pool.map(predict_one,[(a.root,t,CAP) for t in a.cases]))
            list(pool.map(run_case,[(a.root,t) for t in a.cases]))
