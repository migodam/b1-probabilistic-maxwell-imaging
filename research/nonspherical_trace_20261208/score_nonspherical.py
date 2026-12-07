"""Score committed fits against independent complex waves and continuous labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import ncx2, qmc
from threadpoolctl import threadpool_limits

from chart_front import ChartConfig, layout, logratio_parameters, material_at, mode_ids, predict, real_harmonics, seed, surfaces_at
from design import OUT, real_rows
from nonspherical_inverse import legal_block, rms
from reference_mfs import geometry
from vector_reference import directions


HELD=('hold_port','hold_freq')
CUT=.4


def true_material(points, truth):
    x=points-np.asarray(truth['center'])
    r=np.linalg.norm(x,axis=1)
    u=np.divide(x,r[:,None],where=r[:,None]>0,out=np.zeros_like(x))
    m=np.ones(len(points),dtype=complex)
    for specification,epsilon in zip(truth['surfaces'],truth['epsilon']):
        ro=geometry(specification,u)[0]
        m[r<=ro]=complex(*epsilon)
    return m


def calc_material(x,cfg,truth,points):
    v=true_material(points,truth)
    w=material_at(x,cfg,points)
    inside=abs(v-1)>1.e-8
    recovered=abs(w-1)>1.e-8
    n=np.linalg.norm(v-1)
    wall=abs(v-1)>1
    recovered_wall=abs(w-1)>1
    return dict(material_rel=float(np.linalg.norm(w-v)/n),target_rel=float(np.linalg.norm((w-v)[inside])/n),
                background_rel=float(np.linalg.norm((w-v)[~inside])/n),material_IoU=float(np.mean(inside&recovered)/np.mean(inside|recovered)),
                strong_material_IoU=float(np.mean(wall&recovered_wall)/np.mean(wall|recovered_wall)),
                true_strong_volume_lambda3=float(np.mean(wall)*(2*CUT)**3),
                recovered_strong_volume_lambda3=float(np.mean(recovered_wall)*(2*CUT)**3))


def radius_geometry(x,cfg,truth):
    u=directions(4096,.37)
    tc=np.asarray(truth['center'])
    pc=x[:3]
    exact=[geometry(g,u)[0] for g in truth['surfaces']]
    guess=[g.r for g in surfaces_at(x,cfg,u)[0]]
    result={}
    for j,name in enumerate(('outer','inner')):
        if len(exact)<=j or len(guess)<=j:
            continue
        tv=tc+exact[j][:,None]*u-pc
        pv=pc+guess[j][:,None]*u-tc
        tr=np.linalg.norm(tv,axis=1)
        pr=np.linalg.norm(pv,axis=1)
        q=surfaces_at(x,cfg,tv/tr[:,None])[0][j].r
        p=geometry(truth['surfaces'][j],pv/pr[:,None])[0]
        delta=np.r_[tr-q,pr-p]
        result[name+'_radial_rms_lambda']=float(np.sqrt(np.mean(delta**2)))
        result[name+'_radial_p95_lambda']=float(np.quantile(abs(delta),.95))
    if len(exact)==len(guess)==2:
        r0=np.mean(exact[0]-exact[1])
        r1=np.mean(guess[0]-guess[1])
        result.update(true_radial_gap_lambda=float(r0), recovered_radial_gap_lambda=float(r1),
                      mean_radial_gap_rel=float(abs(r1-r0)/r0))
    return result


def held_wave(x,cfg,data):
    return [predict(x,float(data[name+'_ratio']),data[name+'_directions'],cfg,jac=False)[0] for name in HELD]


def project_geometry(truth,cfg):
    """Offline best log-radius approximation, no observations enter the projection."""
    if (len(truth['surfaces'])==2)!=cfg.shell or cfg.wall=='radial':
        return None
    u=directions(4096,.75)
    ro=geometry(truth['surfaces'][0],u)[0]
    outer,_=real_harmonics(u,mode_ids(cfg,'outer'))
    a=np.linalg.lstsq(np.column_stack((np.ones(len(u)),outer)),np.log(ro),rcond=None)[0]
    lay=layout(cfg)
    cavity=truth['epsilon'][1] if cfg.shell else (1.,0.)
    x=seed(cfg,np.r_[truth['center'],np.exp(a[0]),truth['epsilon'][0]],cavity=cavity)
    x[lay.outer]=a[1:]
    if cfg.shell:
        ri=geometry(truth['surfaces'][1],u)[0]
        lo,hi=cfg.fraction_bounds
        inner,_=real_harmonics(u,mode_ids(cfg,'inner'))
        if cfg.wall=='logratio':
            b=np.linalg.lstsq(np.column_stack((np.ones(len(u)),inner)),np.log(ri/ro),rcond=None)[0]
            x[lay.wall0],x[lay.inner],_=logratio_parameters(b[1:],b[0],cfg)
        else:
            fraction=np.clip((ri/ro-lo)/(hi-lo),1.e-5,1-1.e-5)
            b=np.linalg.lstsq(np.column_stack((np.ones(len(u)),inner)),logit(fraction),rcond=None)[0]
            x[lay.wall0]=b[0]
            x[lay.inner]=b[1:]
    return x


def extrapolation(x,cfg,row,source,sealed):
    def tangent(data,name):
        f,d,_=legal_block(data,name)
        return real_rows(predict(x,f,d,cfg,jac=True)[1])
    A=np.vstack([tangent(source,name) for name in row['blocks']])
    _,s,Vh=np.linalg.svd(A,full_matrices=False)
    values={}
    numerical=s>s[0]*1.e-11
    for name in HELD:
        H=tangent(sealed,name)
        response=H@Vh.T
        if np.any(abs(response[:,~numerical])>1.e-8):
            gamma=None
        else:
            gamma=float(np.linalg.norm(response[:,numerical]/s[numerical],2))
        values[name+'_linear_gamma']=gamma
    return values


def one_fit(path,legal_dir,sealed_dir,checkpoints,logwall_dir):
    fit=json.loads(path.read_text())
    if logwall_dir is not None:
        extra=logwall_dir/path.name
        if extra.exists():
            logwall=json.loads(extra.read_text())['arms']
            for arm in ('high','oblique'):
                fit['arms'][arm+'_logwall']=logwall[arm+'_enriched']
    with (np.load(sealed_dir/(path.stem+'.npz'),allow_pickle=False) as s,
          np.load(legal_dir/(path.stem+'.npz'),allow_pickle=False) as source,
          threadpool_limits(limits=1)):
        sigma=float(s['sigma'])
        truth=json.loads(str(s['truth']))
        reference=json.loads(str(s['reference_rms']))
        points=qmc.Sobol(d=3,scramble=True,seed=1637).random_base2(m=17)*(2*CUT)-CUT
        arms={}
        curves=[]
        projected={}
        for name,row in fit['arms'].items():
            cfg=ChartConfig(**row['cfg'])
            x=np.asarray(row['x'])
            fine=replace(cfg,trace_degree=8)
            waves=held_wave(x,cfg,s)
            fine_waves=held_wave(x,fine,s)
            out=dict(fit_sigma=row['fit_sigma'],arm_seconds=row['arm_seconds'],
                     wall_total_seconds=row['arm_seconds']+fit['initialization_seconds'],
                     topology=fit['summary']['topology'],contrast_real=float(x[4]),contrast_loss=float(x[5]),
                     profiled_thickness_snr=row['final'].get('profiled_thickness_snr_10pct'),**row['trace_fits'])
            out.update(calc_material(x,cfg,truth,points))
            out.update(radius_geometry(x,cfg,truth))
            if len(truth['surfaces'])==2 and cfg.shell:
                out['cavity_real'],out['cavity_loss']=x[-2:].tolist()
            for key,y,yfine in zip(HELD,waves,fine_waves):
                noisy=rms(y-s[key+'_obs'],sigma)
                clean=rms(y-s[key+'_clean'],sigma)
                n=len(y)
                out.update({key+'_sigma':noisy,key+'_clean_sigma':clean,
                            key+'_trace_to8_sigma':rms(y-yfine,sigma),
                            key+'_ref_sigma':reference[key],
                            key+'_resampled_noise_pass_probability':float(ncx2.cdf(2*n*1.253**2,2*n,2*n*clean**2))})
            out['both_1253']=all(out[key+'_sigma']<=1.253 for key in HELD)
            out['both_3']=all(out[key+'_sigma']<=3 for key in HELD)
            out.update(extrapolation(x,cfg,row,source,s))
            if cfg not in projected:
                oracle=project_geometry(truth,cfg)
                if oracle is not None:
                    projected[cfg]={key+'_geometry_projection_sigma':rms(z-s[key+'_clean'],sigma)
                                    for key,z in zip(HELD,held_wave(oracle,fine,s))}
                else:
                    projected[cfg]={}
            out.update(projected[cfg])
            arms[name]=out
            if checkpoints:
                low_pts=[v for v in row['coarse']['steps'] if v['jacobian']]
                samples=[low_pts[j] for j in (0,2,5,10,15) if j<len(low_pts)]
                elapsed_before=row['arm_seconds']-row['coarse']['wall_seconds']-row['final']['wall_seconds']
                for p in samples:
                    h=held_wave(np.asarray(p['x']),cfg,s)
                    v={'time_s':fit['initialization_seconds']+elapsed_before+p['seconds'],'fit_sigma':p['fit_sigma'],
                       'trace_factorizations':p['trace_factorizations'],
                       'trace6_replay':True,
                       **{key+'_sigma':rms(z-s[key+'_obs'],sigma) for key,z in zip(HELD,h)}}
                    curves.append(dict(id=path.stem,arm=name,**v))
                curves.append(dict(id=path.stem,arm=name,time_s=out['wall_total_seconds'],
                                   fit_sigma=row['fit_sigma'],trace_factorizations=row['trace_fits']['trace_factorizations'],
                                   trace6_replay=False,**{key+'_sigma':out[key+'_sigma'] for key in HELD}))
        return dict(id=path.stem,truth=truth,reference=reference,
                    qualified=max(reference.values())<=.1,arms=arms,curves=curves)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path,default=OUT/'fits')
    p.add_argument('--legal',type=Path,default=OUT/'legal')
    p.add_argument('--sealed',type=Path,default=OUT/'sealed')
    p.add_argument('--id',nargs='+',required=True)
    p.add_argument('--out',type=Path,default=OUT/'score')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--curves',action='store_true')
    p.add_argument('--logwall',type=Path)
    args=p.parse_args()
    required=[args.fits/(v+'.json') for v in args.id]
    if not all(p.exists() for p in required):
        raise FileNotFoundError('All requested candidate receipts must exist before scoring')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=[j.result() for j in [pool.submit(one_fit,f,args.legal,args.sealed,args.curves,args.logwall) for f in required]]
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    t=[dict(id=v['id'],qualified=v['qualified'],class_=v['truth']['kind'],arm=k,**a)
       for v in records for k,a in v['arms'].items()]
    keys=list(dict.fromkeys(k for r in t for k in r))
    with (args.out/'per_specimen.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=keys,lineterminator='\n')
        w.writeheader()
        w.writerows(t)
    for v in records:
        print(v['id'],v['qualified'],v['truth']['kind'],{k:(round(o['hold_port_sigma'],3),round(o['hold_freq_sigma'],3),round(o['material_rel'],3)) for k,o in v['arms'].items()},flush=True)


if __name__=='__main__':
    main()
