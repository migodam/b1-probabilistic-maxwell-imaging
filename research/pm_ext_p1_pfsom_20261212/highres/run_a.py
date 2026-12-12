"""Frozen 12^3 four-band online comparison. No scorer, vault or test arrays."""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PARENT='port_maxwell_highres_3d_benchmark_20261211'
sys.path.insert(0,str(ROOT/'research'/PARENT))
from contract import (ACTIVE, FIT_FREQS, NC, TARGETS, MATERIAL_BOUNDS, write_npz, take_upper, coded)
from reconstruct import (fixtures, MaterialObjective, ledger_sum, original_mvp, TOLERANCE,
                         LOW_BANDS, FAST_CAP, POLISH_CAP, regularizer)
from stages import fit_stage, stage_target
from material_polish import polish
BASE=ROOT/'.artifacts'/PARENT
OUT=ROOT/'.artifacts'/HERE.parent.name/HERE.name
LIMIT=48.
METHODS=('pm_one_stage','vvna_passive_cov','pf','som','tsom')

def cv(target,snr):
    """Replay the 5-object voting from the original *executed* 24-fold fits."""
    saved=json.loads((BASE/'network_selection.json').read_text())
    read=lambda t,i: json.loads((BASE/'network_cv'/f'{t}_{snr}_{i}.json').read_text())
    records={(t,i):read(t,i) for t in TARGETS for i in range(4)}
    cost=sum(r['seconds'] for r in records.values())/len(TARGETS)
    regularization=[]
    for i,f in enumerate(FIT_FREQS):
        others=[t for t in TARGETS if t!=target]
        r=[records[t,i] for t in others]
        risk=np.array([x['cv_sse'] for x in r])
        scaled=np.mean(risk/np.maximum(risk.min(axis=1,keepdims=True),1e-30),axis=0)
        ridge=r[0]['lambdas'][int(np.argmin(scaled))]
        expected=saved[f'{target}/{snr}/{f:.2f}']
        assert others==expected['other_targets'] and ridge==expected['lambda']
        regularization.append(ridge)
    return regularization,cost

class Deadline(Exception):
    pass

class Trial:
    def __init__(self,target,snr,method,cap):
        self.target,self.snr,self.method,self.cap=target,snr,method,cap
        with np.load(BASE/'legal/design.npz') as d:
            self.gamma=d['gamma'][:4]
            self.s0=d['background_s'][:4]
            assert int(d['n'])==12
        with np.load(BASE/'legal'/f'{target}.npz') as d:
            self.wave=d[f'coded_{snr}']
            self.sigma=float(d[f'coded_sigma_{snr}'])
        self.models=fixtures(12)
        self.before=ledger_sum(self.models)
        self.x0=np.full(1728,.025)
        self.ridges,self.cv_cost=cv(target,snr) if method=='vvna_passive_cov' else ([],0.)
        self.stage_wall=self.stage_cpu=0.
        self.log=[]
        self.snap=[]
        self.extra={}
        self.stage='init'
        self.accepted=0
        self.obj=None
        self.started,self.startcpu=perf_counter(),process_time()

    def elapsed(self):
        return perf_counter()-self.started

    def check(self):
        if self.elapsed()>=self.cap:
            raise Deadline

    def stage_one(self):
        targets,weights,spectra=[],[],[]
        for i,ridge in enumerate(self.ridges):
            self.stage=f'passive_{i}'
            st=fit_stage(self.s0[i],ACTIVE,self.gamma[i],self.wave[i],self.sigma,True,
                         max_nfev=180,selected_lambda=ridge)
            point,weight=stage_target(st,True)
            targets.append(point)
            weights.append(weight)
            spectra.append(st['sigma_max'])
            self.check()
        assert max(spectra)<=1+1e-8
        self.extra.update(fit_network_norm=spectra,cv_ridge=self.ridges)
        self.stage_wall=self.elapsed()
        self.stage_cpu=process_time()-self.startcpu
        return dict(target=np.array(targets),whiten=np.array(weights))

    def pay(self,x,cost,res,it):
        assert np.isfinite(cost) and res<=1.e-5 and np.all(np.isfinite(x))
        t=self.elapsed()
        if t>self.cap:
            raise Deadline
        self.log.append([t,process_time()-self.startcpu,it,cost,res,original_mvp(self.models,self.before)])
        self.snap.append(x.copy())

    def dbim(self):
        stage=self.stage_one() if self.ridges else None
        self.obj=obj=MaterialObjective(self.models,self.method,self.gamma,self.wave,self.sigma,stage)
        def fun(x):
            self.check()
            value=obj.fun(x)
            self.check()
            return value
        def record(x):
            e=fun(x)
            self.pay(x,.5*(e@e),obj.max_state,self.accepted)
        x=self.x0
        for nb,cap in (*LOW_BANDS,(4,FAST_CAP)):
            self.stage=f'trf_{nb}'
            obj.use_bands(nb)
            if nb==4:
                record(x)
            def callback(intermediate_result):
                self.accepted+=1
                if nb==4:
                    record(intermediate_result.x)
                self.check()
            result=least_squares(fun,x,jac=obj.jac,bounds=MATERIAL_BOUNDS,method='trf',
                        tr_solver='lsmr',tr_options=dict(maxiter=28,atol=1e-5,btol=1e-5),
                        max_nfev=cap,callback=callback,**TOLERANCE)
            x=result.x
        if not np.array_equal(x,self.snap[-1]):
            record(x)
        self.stage='box_gn'
        def accept(z,event):
            self.accepted+=1
            record(z)
        result=polish(fun,obj.jac,x,MATERIAL_BOUNDS,max_nfev=POLISH_CAP,callback=accept,
                      data_rows=len(fun(x))-obj.penalty.shape[0],**TOLERANCE)
        return 'polish_'+str(result.stop)

    def audit(self,x,it,seed=False):
        self.stage='four_frequency_audit'
        err=0.
        ss=[]
        for i,model in enumerate(self.models):
            self.check()
            s,_,self.cache[i],res=model.evaluate(x,cache=self.cache[i])
            err=max(err,res)
            ss.append(coded(s,self.gamma[i]))
        r=take_upper(np.asarray(ss)-self.wave)/self.sigma
        p=self.reg@x
        self.pay(x,.5*(np.vdot(r,r).real+p@p)/NC,err,it)

    def run(self):
        try:
            if self.method in METHODS[:2]:
                reason=self.dbim()
            else:
                from current_a import optimize
                self.reg=regularizer(12)
                self.cache=[None]*4
                self.audit(self.x0,0)
                reason=optimize(self)
        except Deadline:
            reason='time_limit_'+self.stage
        total,cpu=self.elapsed(),process_time()-self.startcpu
        if not self.log:
            failed=OUT/'failures'
            failed.mkdir(parents=True,exist_ok=True)
            with (failed/f'{self.target}_{self.snr}_{self.method}.jsonl').open('a') as fp:
                print(json.dumps(dict(target=self.target,snr=self.snr,method=self.method,
                                     wall=total,cpu=cpu,reason=reason,cap=self.cap)),file=fp)
            raise ArithmeticError(f'no 4-band accepted point {self.target} {self.method} {reason}')
        timeline=np.array(self.log)
        idx=int(timeline[:,3].argmin()) if self.method not in METHODS[:2] else len(timeline)-1
        t,c,it,obj,res,mvp=timeline[idx]
        return dict(target=self.target,snr_db=self.snr,method=self.method,seconds=t,cpu_seconds=c,
                    x=self.snap[idx].reshape((12,)*3),state_defect=res,iterations=int(it),
                    objective=obj,mvp=int(mvp),wall_total=total,cpu_total=cpu,
                    total_evaluated_mvp=original_mvp(self.models,self.before),stop=reason,
                    stage1_seconds=self.stage_wall,stage1_cpu_seconds=self.stage_cpu,
                    stage1_wall_s_allocated_cv=self.cv_cost,cap_seconds=self.cap,
                    fixture_shared_setup_seconds=sum(m.ledger['fixture_setup_wall_s'] for m in self.models),
                    acquisition_seconds=48.,trace=timeline,materials=np.array(self.snap),selected=idx,**self.extra)

def job(args):
    name,snr,method,cap,folder=args
    path=OUT/folder/f'{name}_{snr}_{method}.npz'
    if path.exists():
        with np.load(path) as p:
            assert float(p['cap_seconds'])==cap
        return 'exists '+path.name
    print('start',name,snr,method,flush=True)
    # Warm the python modules equally, special construction and SVD are timed.
    if method not in METHODS[:2]:
        import current_a
    result=Trial(name,snr,method,cap).run()
    write_npz(path,**result)
    return ' '.join(str(a) for a in ('done',name,snr,method,len(result['trace']),
                    result['seconds'],result['objective'],result['wall_total'],result['stop']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--methods',nargs='+',default=METHODS)
    p.add_argument('--targets',nargs='+',default=TARGETS)
    p.add_argument('--snrs',type=int,nargs='+',default=(70,80))
    p.add_argument('--cap',type=float,default=LIMIT)
    p.add_argument('--folder',default='fit')
    a=p.parse_args()
    assert a.folder!='fit' or a.cap==LIMIT
    jobs=[(t,s,m,a.cap,a.folder) for i,t in enumerate(a.targets)
          for s in a.snrs for m in list(a.methods)[i%len(a.methods):]+list(a.methods)[:i%len(a.methods)]]
    with ProcessPoolExecutor(a.workers) as pool:
        tasks=[pool.submit(job,j) for j in jobs]
        failed=[]
        for ft in as_completed(tasks):
            try:
                print(ft.result(),flush=True)
            except Exception as error:
                print('FAIL',jobs[tasks.index(ft)],repr(error),flush=True)
                failed.append(jobs[tasks.index(ft)])
        if failed:
            raise RuntimeError(f'Incomplete endpoints: {failed}')
