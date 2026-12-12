"""Paired 3-D reconstruction. Only legal training data enter this program."""
from pathlib import Path
from time import perf_counter as clock, process_time as cpu
import os
for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
import argparse, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numpy.linalg import norm

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
BASE = RESEARCH / 'port_maxwell_highres_3d_benchmark_20261211'
DEFAULT = RESEARCH.parent / '.artifacts' / HERE.parent.name
sys.path[:0] = [str(BASE), str(RESEARCH / 'port_maxwell_gpu_fresnel_20261207' / 'refine')]
from contract import (ACTIVE, FIT_FREQS, FREQUENCIES, TARGETS, NC, coded, take_upper,
                      write_json, write_npz)
from stages import fit_stage
from physics import Fixture
from reconstruct import MaterialObjective, estimate, ledger_sum
from cie3d import CIEBlock, CIEStage, solve_cie3d

CASES = TARGETS + ('eccentric_core_shell_high','hollow_cube_high')
METHODS = ('DBIM-LM','CIE-I','PS-CIE','Cayley','Port-Cayley')
GRID = 12
STAGES = (CIEStage(3,6.,6.),CIEStage(5,1.,1.))
CAP = 12.
EYE = np.eye(16)

def to_columns(v):
    return v.reshape(len(v),3,-1).transpose(2,1,0).reshape(-1,len(v))

def to_batch(v):
    return np.ascontiguousarray(v.reshape(-1,3,16).transpose(2,1,0).reshape(16,3,GRID,GRID,GRID))

class Reference:
    """G, H and B in voxel-major column convention for prescribed virtual drives."""
    def __init__(self,fx,S,loaded):
        self.fx = fx
        self.B = np.ascontiguousarray(to_columns(fx._B128))
        self.H = fx.port_factor * self.B.T
        self.U = fx._P if loaded else np.zeros_like(fx._P)
        self.D = 2*np.linalg.inv(EYE-S)-EYE-fx._Z0
        self.T = np.linalg.inv(EYE + self.U @ self.D)
        self.obs = self.D @ self.T
        self.R = self.B @ self.U if loaded else None
        self.alpha = fx.alpha

    def green(self,j):
        v = to_columns(self.fx._apply_green(to_batch(j).astype(np.complex64,copy=False)))
        if self.R is not None:
            v = v - self.R @ (self.H @ j)
        return v

    def cie(self):
        def apply(j):
            return (self.alpha * self.green(j)).astype(np.complex64)
        return CIEBlock(self.B, self.obs, self.alpha * self.H, apply,
                        lambda j:apply(j.conj()).conj(),label=self.fx.freq)

    def cayley_setup(self):
        self.pinv = self.H.conj().T @ np.linalg.inv(self.H @ self.H.conj().T)
        self.j = self.pinv @ self.obs
        self.e = self.B + self.green(self.j)

    def cayley_step(self,x):
        # Global GMRES(4) for correction on the shifted background, gamma=1.
        X = self.alpha * np.repeat(x,3)[:,None]
        rhs = -1j * (self.j-X*self.e)/(1-1j*X)
        h = np.zeros((5,4),complex)
        b = np.zeros(5,complex)
        b[0] = norm(rhs)
        if not b[0]:
            return 0., 0.
        basis = [rhs/b[0]]
        for k in range(4):
            v = self.green(basis[k]) + 1j*basis[k]
            for a in range(k+1):
                h[a,k] = np.vdot(basis[a],v)
                v -= h[a,k]*basis[a]
            h[k+1,k] = norm(v)
            if abs(h[k+1,k]) < 1e-13:
                break
            basis.append(v/h[k+1,k])
        w = np.linalg.lstsq(h[:k+2,:k+1], b[:k+2],rcond=None)[0]
        delta = sum(w[l]*basis[l] for l in range(k+1))
        ierr = norm(self.green(delta)+1j*delta-rhs)/abs(b[0])
        raw = self.j + delta
        self.j = raw + self.pinv @ (self.obs-self.H @ raw)
        self.e = self.B + self.green(self.j)
        return float(ierr), float(norm(self.H@self.j-self.obs)/norm(self.obs))

class EndBudget(Exception):
    pass

class Solve:
    def __init__(self,root,target,method,budget):
        self.method = method
        self.target = target
        self.budget = budget
        self.out = root/'synthetic'
        self.tag = f'{target}_{method}'
        legal = root/'acquisition'/'legal'
        start = clock()
        with np.load(legal/'design.npz') as cfg:
            self.gamma,self.s0 = cfg['gamma'],cfg['background_s']
            assert int(cfg['n']) == GRID and np.allclose(cfg['frequency_ghz'], FIT_FREQS)
        with np.load(legal/(target+'.npz')) as data:
            self.sigma, self.wave = float(data['coded_sigma_70']), data['coded_70']
        self.read_s = clock()-start
        self.blank = np.array([coded(s,g) for s,g in zip(self.s0,self.gamma)])
        self.contrast_norm = norm(take_upper(self.wave-self.blank))
        self.x0 = np.full(GRID**3,.025)
        self.xs, self.history, self.audits = [], [], []
        self.extra, self.net = {}, []
        self.best = np.inf
        self.bestindex = None
        self.selwave = None

    def sec(self):
        return clock()-self.t

    def check(self):
        if self.sec() >= self.budget:
            raise EndBudget

    def save(self,x,row):
        self.xs.append(x.copy())
        row.update(seconds=self.sec(), cpu_seconds=cpu()-self.c,
                   mvp=ledger_sum(self.fx)['green_apply_rhs'])
        self.history.append(row)
        self.check()

    def audit(self):
        self.check()
        i = len(self.xs)-1
        x = self.xs[i]
        t = self.sec()
        try:
            r,j = self.obj.evaluate(x)
        except ArithmeticError as exc:
            self.audits.append(dict(index=i,seconds=self.sec(),status=str(exc),eligible=False))
            self.check()
            return np.inf,None,None
        value = float(.5*(r@r))
        predicted = np.array([coded(s,g) for s,g in zip(self.obj.snapshot,self.gamma)])
        err = norm(take_upper(predicted-self.wave))
        maxres = max(f.last_audit['max_original_residual'] for f in self.fx)
        elapsed = self.sec()
        row = dict(index=i,seconds=elapsed,cpu_seconds=cpu()-self.c,eval_seconds=elapsed-t,
                   objective=value, train_delta=float(err/self.contrast_norm),
                   train_sigma=float(err/self.sigma/np.sqrt(NC)), max_residual=maxres,
                   mvp=ledger_sum(self.fx)['green_apply_rhs'], eligible=elapsed<=self.budget,
                   status='verified' if elapsed<=self.budget else 'late')
        self.audits.append(row)
        if row['eligible'] and value < self.best:
            self.best = value
            self.bestindex = i
            self.selwave = predicted.copy()
        self.check()
        return value,r,j

    def dbim(self,base):
        # Projected accelerated iterations for the damped tangent subproblem.
        f,r,A = base
        x = self.x0
        damping = .01
        v = np.random.default_rng(1729).normal(size=x.size)
        for outer in range(1,1001):
            for _ in range(9):
                w = A.rmatvec(A @ v)
                v = w/max(norm(w),1e-30)
            L = 1.1*norm(A@v)**2
            lam = max(1e-8,L*damping)
            d = z = np.zeros_like(x)
            for k in range(60):
                grad = A.rmatvec(A@z+r)+lam*z
                step = np.clip(x+z-grad/(L+lam),0,10)-x
                z,d = step + (k/(k+3))*(step-d),step
            trial = np.clip(x+d,0,10)
            self.save(trial,dict(step=outer,lm=float(lam),stage=1,delta=float(norm(d))))
            val,rr,JJ = self.audit()
            if val < f:
                x,f,r,A = trial,val,rr,JJ
                damping = max(1e-8,damping*.5)
            else:
                damping = min(1e6,damping*4)
            if norm(d) < 1e-5*(1+norm(x)):
                return 'small_step'
        return 'step_cap'

    def auxiliary(self):
        refs = []
        for f,g,s,wave in zip(self.fx,self.gamma,self.s0,self.wave):
            net = fit_stage(s,ACTIVE,g,wave,self.sigma,False,max_nfev=12,selected_lambda=1/.06**2)
            self.net.append(net['S'])
            ref = Reference(f,net['S'],self.method in ('PS-CIE','Port-Cayley'))
            refs.append(ref)
            self.extra.setdefault('network',[]).append(dict(
                seconds=net['seconds'],sse=net['data_sse'],nfev=int(net['nfev']),
                sigma_max=net['sigma_max'],cond_T=float(np.linalg.cond(ref.T)),
                cond_Is=float(np.linalg.cond(EYE-net['S']))))
        self.check()
        def callback(x,row):
            self.save(x.real.copy().ravel(),row)
            if row['step'] in (1,4,8) or row['step']%16==0:
                self.audit()

        if self.method in ('CIE-I','PS-CIE'):
            output = solve_cie3d([a.cie() for a in refs],(GRID,)*3,stages=STAGES,
                                  bounds=((0.,10.),(0.,0.)), noise_relative=.10,
                                  initial=self.x0, dtype=np.complex64, on_iterate=callback,
                                  coefficient_tol=1e-3,return_currents=False)
            self.extra['stages'] = output['stages']
            return output['stop']
        for a in refs:
            a.cayley_setup()
        x = self.x0
        for k in range(1,1001):
            num = np.zeros(x.size)
            den = np.zeros(x.size)
            residual = denom = 0.
            inner,drift = [],[]
            for a in refs:
                ei,ed = a.cayley_step(x)
                inner.append(ei)
                drift.append(ed)
                u = a.alpha*a.e
                num += (u.conj()*a.j).real.reshape(x.size,-1).sum(axis=1)
                den += (abs(u)**2).reshape(x.size,-1).sum(axis=1)
                denom += norm(a.j)**2
            xnext = np.clip(np.divide(num,den,out=x.copy(),where=den>0),0,10)
            for a in refs:
                residual += norm(a.j - (a.alpha*np.repeat(xnext,3)[:,None])*a.e)**2
            callback(xnext,dict(step=k,stage=1,delta=float(norm(xnext-x)),
                                inner_max=max(inner),inner=inner,projection_error=max(drift),
                                auxiliary_rel=float(np.sqrt(residual/denom))))
            x = xnext
        return 'step_cap'

    def run(self):
        self.t,self.c = clock(),cpu()
        self.fx = [Fixture(GRID,f) for f in FIT_FREQS]
        self.obj = MaterialObjective(self.fx,'pm_one_stage',self.gamma,self.wave,self.sigma,None)
        self.setup_s = self.sec()
        try:
            self.save(self.x0,dict(step=0,stage=0))
            base = self.audit()
            why = self.dbim(base) if self.method=='DBIM-LM' else self.auxiliary()
        except EndBudget:
            why = 'wall_limit'
        end,cost = self.sec(),cpu()-self.c
        assert self.bestindex is not None
        extras = dict(read_s=self.read_s,setup_s=self.setup_s,seconds=end,cpu_seconds=cost,
                      stop=why,budget=self.budget,method=self.method,target=self.target,
                      selected=self.bestindex,objective=self.best,history=self.history,
                      audits=self.audits,mvp=ledger_sum(self.fx)['green_apply_rhs'],**self.extra)
        t = clock()
        write_npz(self.out/'runs'/(self.tag+'.npz'),trajectory=np.array(self.xs),
                  selected=self.bestindex,train=self.selwave,network=np.array(self.net))
        extras['save_s'] = clock()-t
        write_json(self.out/'runs'/(self.tag+'.json'),extras)
        print(self.tag,why,round(end,3),'steps',len(self.history)-1,'selected',self.bestindex,
              'objective',round(self.best,4),flush=True)
        return extras

def invert_one(args):
    root,target,cap = args
    i = CASES.index(target)%len(METHODS)
    for m in METHODS[i:]+METHODS[:i]:
        mark = root/'synthetic'/'runs'/f'{target}_{m}.json'
        if mark.exists():
            assert json.loads(mark.read_text())['budget']==cap
            continue
        Solve(root,target,m,cap).run()

def predict_one(args):
    root,target,cap = args
    out = root/'synthetic'
    with np.load(root/'acquisition'/'legal'/'design.npz') as cfg:
        gamma = cfg['gamma']
    t = clock()
    model = [Fixture(GRID,f,held=True) for f in FREQUENCIES]
    setup = clock()-t
    for m in METHODS:
        tag = target+'_'+m
        dst = out/'predictions'/(tag+'.npz')
        if dst.exists():
            continue
        with np.load(out/'runs'/(tag+'.npz')) as data:
            x = data['trajectory'][int(data['selected'])].reshape((GRID,)*3)
        start = cpu()
        sf,h1,h2,res,secs,mvp = estimate(x,model,gamma)
        write_npz(dst,x=x,h1=h1,h2=h2,fit_s=sf,max_residual=res,seconds=secs,
                  setup_per_arm=setup/5,cpu_seconds=cpu()-start,mvp=mvp)
        print('prediction',tag,round(secs,3),res,flush=True)

def seal(root):
    out = root/'synthetic'
    rows = []
    for target in CASES:
        for method in METHODS:
            tag = target+'_'+method
            receipt = json.loads((out/'runs'/(tag+'.json')).read_text())
            with np.load(out/'runs'/(tag+'.npz')) as d,np.load(out/'predictions'/(tag+'.npz')) as p:
                ok = [r for r in receipt['audits'] if r['eligible']]
                assert all(r['seconds']<=CAP and r['max_residual']<=1e-5 for r in ok)
                assert int(d['selected']) == min(ok,key=lambda a:a['objective'])['index']
                assert np.array_equal(p['x'].ravel(),d['trajectory'][int(d['selected'])])
                assert p['h1'].shape == (4,24,2,4) and p['h2'].shape == (24,4,4)
                assert np.isfinite(p['h1']).all() and np.isfinite(p['h2']).all()
                assert p['max_residual'] < 1e-5 and receipt['budget']==CAP
                rows.append(tag)
    write_json(out/'sealed.json',dict(complete=True,files=rows,budget=CAP))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--cases',nargs='+',default=CASES,choices=CASES)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--mode',choices=['invert','predict','seal'],default='invert')
    args = p.parse_args()
    if args.mode=='seal':
        seal(args.root)
        return
    f = invert_one if args.mode=='invert' else predict_one
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(f,[(args.root,t,CAP) for t in args.cases]))

if __name__=='__main__':
    main()
