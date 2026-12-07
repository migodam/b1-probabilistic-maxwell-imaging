"""Blind, joint shape/medium trust-region inversion of raw complex port waves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from chart_front import ChartConfig, bounds, embed, initialize_state, layout, predict, read_state, seed, surfaces_at
from design import COMMON, OUT, residualize
from radial_seed import radial_candidates
from vector_reference import directions


class ModelFit:
    def __init__(self, blocks, cfg, sigma, reuse=False):
        self.blocks = blocks
        self.cfg = cfg
        self.sigma = sigma
        self.observations = np.concatenate([block[2] for block in blocks])
        self.x = None
        self.wave = None
        self.tangent = None
        self.reuse = reuse
        self.states = None
        self.replay = []
        self.count = dict(trace_factorizations=0, trace_rhs=0, trace_tangent_rhs=0)
        self.start = perf_counter()

    def real_rows(self, a):
        return np.concatenate((a.real,a.imag),axis=0)*np.sqrt(2.)/self.sigma

    def evaluate(self, x, jac=False):
        if self.x is None or not np.array_equal(x, self.x):
            self.x = x.copy()
            self.wave = self.tangent = self.states = None
        if self.wave is not None and (not jac or self.tangent is not None):
            return
        if self.reuse:
            if self.states is None:
                self.states=[initialize_state(x,f,d,self.cfg) for f,d,_ in self.blocks]
            result=[read_state(state,jac=jac) for state in self.states]
        else:
            result=[predict(x,f,d,self.cfg,jac=jac) for f,d,_ in self.blocks]
        self.wave = np.concatenate([v[0] for v in result])
        if jac:
            self.tangent = np.concatenate([v[1] for v in result])
        for wave,derivative,counts in result:
            for name in self.count:
                self.count[name] += counts[name]
        self.replay.append(dict(seconds=perf_counter()-self.start,
                                fit_sigma=rms(self.wave-self.observations,self.sigma),
                                trace_factorizations=self.count['trace_factorizations'],
                                trace_rhs=self.count['trace_rhs'],
                                trace_tangent_rhs=self.count['trace_tangent_rhs'],
                                jacobian=jac,x=x.tolist()))

    def fun(self,x):
        self.evaluate(x)
        return self.real_rows(self.wave-self.observations)

    def jac(self,x):
        self.evaluate(x,True)
        return self.real_rows(self.tangent)


def rms(value,sigma):
    return float(np.sqrt(np.mean(abs(value)**2))/sigma)


def physical_bounds(cfg):
    low,high=bounds(cfg)
    low[4:6],high[4:6]=[6.,0.],[12.,.45]
    cavity=layout(cfg).cavity
    if cavity is not None:
        low[cavity],high[cavity]=[1.,0.],[1.35,.04]
    return low,high


def fit(blocks,cfg,x0,sigma,max_nfev,reuse=False,interval=None):
    model=ModelFit(blocks,cfg,sigma,reuse)
    low,high=physical_bounds(cfg)
    if interval is not None:
        low,high=interval
    result=least_squares(model.fun,np.clip(x0,low+1.e-8,high-1.e-8),jac=model.jac,
                         bounds=(low,high),x_scale='jac',max_nfev=max_nfev,
                         ftol=2.e-5,xtol=2.e-5,gtol=4.e-4)
    J=model.jac(result.x)
    pack=dict(x=result.x.tolist(),cfg=asdict(cfg),fit_sigma=rms(model.wave-model.observations,sigma),
              objective=float(np.linalg.norm(result.fun)**2),fit_complex=len(model.observations),
              wall_seconds=perf_counter()-model.start,nfev=result.nfev,njev=result.njev,
              optimality=float(result.optimality),stop=result.message,active=result.active_mask.tolist(),
              spectrum=svdvals(J).tolist(),steps=model.replay,**model.count)
    if cfg.shell:
        lay=layout(cfg)
        thick=lay.wall0
        col=[i for i in range(len(result.x)) if i!=thick]
        surfaces,_,derivatives=surfaces_at(result.x,cfg,directions(500,.43),jac=True)
        gap=float(np.mean(surfaces[0].r-surfaces[1].r))
        dgap=float(np.mean(derivatives[0][0][:,thick]-derivatives[1][0][:,thick]))
        ff=abs(gap/dgap)
        pack['profiled_thickness_snr_10pct']=float(np.linalg.norm(residualize(J[:,[thick]],J[:,col]))*.1*ff)
        target=[4,5,thick]
        N=J[:,[i for i in range(len(result.x)) if i not in target]]
        pack['material_thickness_spectrum']=svdvals(residualize(J[:,target],N)*[1.,.1,.1*ff]).tolist()
    return result.x,pack


def bootstrap(blocks,sigma):
    results=[]
    for shell in (False,True):
        (seed_cost,radial),radial_calls=radial_candidates(blocks,shell,1.14+.02j)
        cfg=ChartConfig(outer_degree=3,thickness_degree=int(shell),shell=shell,trace_degree=4)
        x0=seed(cfg,radial[:6],fraction=(radial[6] if shell else .78),cavity=(1.14,.02))
        x,receipt=fit(blocks,cfg,x0,sigma,max_nfev=17)
        score=receipt['objective']+len(x)*np.log(2*receipt['fit_complex'])
        receipt.update(BIC=float(score),radial_calls=radial_calls,radial_cost=float(seed_cost),radial=radial.tolist())
        results.append((score,cfg,x,receipt))
    _,cfg,x,_=min(results,key=lambda row:row[0])
    return cfg,x,[item[-1] for item in results]


def arm_configs(selected):
    request={'repeat_full':('repeat',False),'high_full':('hi',False),'oblique_full':('ob2',False),
             'design_tied':(selected,True)}
    return request


def legal_block(packet,name):
    return float(packet[name+'_ratio']),packet[name+'_directions'],packet[name+'_obs']


def run_specimen(job):
    source,dest,selected,max_nfev=job
    ident=source.stem
    target=dest/(ident+'.json')
    if target.exists():
        return json.loads(target.read_text())['summary']
    start=perf_counter()
    with (np.load(source,allow_pickle=False) as data, threadpool_limits(limits=1)):
        sigma=float(data['sigma'])
        common=[legal_block(data,name) for name in COMMON]
        boot_cfg,x0,boot=bootstrap(common,sigma)
        initialization_seconds=perf_counter()-start
        print(ident,'legal topology','shell' if boot_cfg.shell else 'solid',
              'bootstrap RMS',[round(b['fit_sigma'],4) for b in boot],flush=True)
        arms={}
        for name,(extension,tied) in arm_configs(selected).items():
            cfg=ChartConfig(outer_degree=4,thickness_degree=0 if tied else 2,
                            shell=boot_cfg.shell,trace_degree=5)
            if cfg.shell and tied:
                init_cfg=replace(boot_cfg,thickness_degree=0)
                init_lay=layout(boot_cfg)
                approx=np.r_[x0[:init_lay.wall0+1],x0[init_lay.cavity]]
                warm=embed(approx,init_cfg,cfg)
            else:
                warm=embed(x0,boot_cfg,cfg)
            packets=common+[legal_block(data,extension)]
            x,coarse=fit(packets,cfg,warm,sigma,max_nfev=max_nfev)
            cfg=replace(cfg,trace_degree=6)
            x,final=fit(packets,cfg,x,sigma,max_nfev=8)
            total=coarse['wall_seconds']+final['wall_seconds']
            counts={key:coarse[key]+final[key] for key in ('trace_factorizations','trace_rhs','trace_tangent_rhs')}
            arms[name]=dict(blocks=[*COMMON,extension],x=x.tolist(),cfg=asdict(cfg),coarse=coarse,final=final,
                            arm_seconds=total,trace_fits=counts,fit_sigma=final['fit_sigma'])
            print(ident,name,'FIT',round(final['fit_sigma'],4),'s',round(total,1),'factorizations',counts['trace_factorizations'],flush=True)
        summary=dict(id=ident,topology='shell' if boot_cfg.shell else 'solid',seconds=perf_counter()-start,
                     fit={k:a['fit_sigma'] for k,a in arms.items()})
        values=dict(summary=summary,topology_init=boot,initialization_seconds=initialization_seconds,
                    source=source.name,design=selected,sigma=sigma,arms=arms)
        temp=target.with_suffix('.partial')
        temp.write_text(json.dumps(values,indent=2,allow_nan=False)+'\n')
        temp.replace(target)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legal',type=Path,default=OUT/'legal')
    p.add_argument('--design',type=Path,default=OUT/'design.json')
    p.add_argument('--out',type=Path,default=OUT/'fits')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--coarse-nfev',type=int,default=22)
    p.add_argument('--id',nargs='+')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    design=json.loads(args.design.read_text())
    paths=sorted(args.legal.glob('*.npz')) if args.id is None else [args.legal/(k+'.npz') for k in args.id]
    if not paths:
        raise FileNotFoundError(args.legal)
    arguments=[(path,args.out,design['selected'],args.coarse_nfev) for path in paths]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        print(json.dumps(list(pool.map(run_specimen,arguments)),indent=2),flush=True)


if __name__=='__main__':
    main()
