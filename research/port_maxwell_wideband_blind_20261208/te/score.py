"""Offline-only scoring of already sealed coefficient files, never imported online."""
import argparse
import fcntl
import json
import resource
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d,label
from scipy.stats import chi2

from acquire import FiniteVolume, path as reference_path
from geometry import CASES, material, specimens
from rig import BACKGROUND, FIT, FREQUENCIES, ROI, SIGMA, rms, scattering, split_wave, wave_blocks
from vie import Electric, integrated_material, mode_basis

HERE=Path(__file__).resolve().parent
ARMS=('te','te_drop','tm')
TRAIN=(-1,)
H1=(0,1,2,)
H2=(3,)


def mapper(coeff,x,y):
    shape=np.broadcast_shapes(np.shape(x),np.shape(y))
    x,y=np.broadcast_to(x,shape),np.broadcast_to(y,shape)
    px=np.clip((x+ROI)/(.0625*ROI),0,32)
    py=np.clip((y+ROI)/(.0625*ROI),0,32)
    ix,iy=np.minimum(px.astype(int),31),np.minimum(py.astype(int),31)
    dx,dy=px-ix,py-iy
    weight=np.clip((ROI-np.maximum(abs(x),abs(y)))/(.06*ROI),0,1)
    return weight*((1-dy)*((1-dx)*coeff[iy,ix]+dx*coeff[iy,ix+1]) +
                   dy*((1-dx)*coeff[iy+1,ix]+dx*coeff[iy+1,ix+1]))


def panel_grid(case,coeff):
    truth=specimens()[case]
    axis=(np.arange(397)+.5-397/2)*2*ROI/397
    true=material(truth,axis[None,:],axis[:,None])
    reconstructed=mapper(coeff,axis[None,:],axis[:,None])
    target=true>.5
    restored=reconstructed>.5
    error=reconstructed-true
    summary={
        'relative_l2':float(np.linalg.norm(error)/np.linalg.norm(true)),
        'internal_rms_error':rms(error[target]),'background_false_positive_rms':rms(error[~target]),
        'iou':float(np.count_nonzero(target & restored)/np.count_nonzero(target | restored)),
        'background_false_positive_fraction':float(np.mean(restored[~target])),
    }
    if truth[0]=='slit':
        _,cx,cy,a,_,theta,_,_,gap=truth
        r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        center=np.array([cx,cy])+r@(a*np.array([.12,-.06]))
        interior=tuple(np.argmin(abs(axis[None,:]-center[::-1,None]),axis=1))
        annulus=np.max(np.abs(np.stack(np.meshgrid(axis,axis),axis=-1)),axis=-1)>.93*ROI
        paths={}
        for name,grid in (('truth',true),('reconstructed',reconstructed)):
            cc,_=label(grid<=.5)
            inside=cc[interior]
            paths[name]=bool(inside and np.any(annulus & (cc==inside)))
        probes=np.linspace(-.2*a,.27*a,401)
        ray=np.array([cx,cy])[:,None]+r@np.vstack((np.full_like(probes,.85*a),probes))
        in_gap=abs(probes-.055*a)<.5*gap*a
        observed=mapper(coeff,*ray)
        summary.update(gap_path_open_truth=paths['truth'],gap_path_open_reconstructed=paths['reconstructed'],
                       fraction_true_gap_predicted_open=float(np.mean(observed[in_gap]<=.5)))
    return summary,axis,reconstructed,true


def percentile_limit(n):
    return float(np.sqrt(chi2.ppf(.975,2*n)/(2*n)))


def metrics(pred,path,case,kind):
    keep=np.load(path/f'{case}_{kind}.npz')
    signal_file=HERE/'native_signal_rms_sigma.json'
    snr=json.loads(signal_file.read_text())[kind][case] if signal_file.exists() else {}
    detailed={}
    collective={}
    for block in ('h1_same','h1_cross','h2_same','h2_cross'):
        residual=[]
        clean=[]
        signal=[]
        for key,estimate in pred.items():
            if key.endswith(block):
                physical=keep[key]
                noiseless=keep[f'clean_{key}']
                full=estimate-physical
                residual.append(full)
                clean.append(estimate-noiseless)
                diff_signal=snr.get(key[1:],0.)
                signal.append((diff_signal,len(full)))
                detailed[key]={'sigma':rms(full)/SIGMA,'noiseless_sigma':rms(estimate-noiseless)/SIGMA,
                               'complex_count':len(full),'absolute_rms':rms(full),
                               'native_signal_rms_sigma':diff_signal,
                               'noiseless_error_over_signal':
                                   rms(estimate-noiseless)/(SIGMA*diff_signal) if diff_signal else None}
        if not residual:
            continue
        r=np.concatenate(residual)
        standard=percentile_limit(len(r))
        reference_snr=float(np.sqrt(sum(val*val*num for val,num in signal)/len(r)))
        no_noise=rms(np.concatenate(clean))/SIGMA
        collective[block]={'sigma':rms(r)/SIGMA,'noiseless_sigma':no_noise,
                           'native_signal_rms_sigma':reference_snr,
                           'noiseless_error_over_signal':no_noise/reference_snr if reference_snr else None,
                           'complex_count':len(r),'threshold_sigma':standard,'pass':rms(r)/SIGMA<=standard}
    return {'aggregate':collective,'by_frequency':detailed}


def fvm_predictions(fv,n,coeff,keep_fields):
    fn=partial(mapper,coeff)
    outputs={'te':{},'tm':{}}
    field=None
    for solver,f in zip(fv,FREQUENCIES,strict=True):
        te_keep=keep_fields and f==1.
        full=solver.solve(fn,samples=3,keep_field=te_keep,polarizations=('te','tm4'))
        for kind in outputs:
            for name,arr in wave_blocks(full[kind],f).items():
                outputs[kind][f'f{f:.2f}_{name}']=arr
        if te_keep:
            field=full
    return outputs,field


def section_paths(spec):
    # Extract the CAD level set on an independently much finer plotting and
    # quadrature support; normals face from material toward air.
    import contourpy
    c=np.linspace(-ROI,ROI,1201)
    level=material(spec,c[None,:],c[:,None])
    lines=contourpy.contour_generator(x=c,y=c,z=level).lines(.5)
    samples=[]
    for line in lines:
        u=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        count=max(int(u[-1]/.0012),16)
        ds=np.full(count,u[-1]/count)
        samples_pos=(np.arange(count)+.5)*ds[0]
        point=np.column_stack([np.interp(samples_pos,u,xy) for xy in line.T])
        smooth=gaussian_filter1d(point,.003/ds[0],axis=0,mode='wrap')
        tangent=np.roll(smooth,-1,axis=0)-np.roll(smooth,1,axis=0)
        normal=tangent[:,::-1]*np.array([-1,1])/np.linalg.norm(tangent,axis=1)[:,None]
        inward=material(spec,*(point-.003*normal).T)>material(spec,*(point+.003*normal).T)
        normal[~inward]*=-1
        samples.append((point,normal,ds))
    return [np.concatenate([x[i] for x in samples],axis=0) for i in range(3)]


def traces(fv,field,spec,geometry,coeff=None):
    point,norm,ds=geometry
    x,mid=fv.x,fv.mid
    f=1.
    _,current=scattering(field['te'],f,'train',True)
    source=int(np.flatnonzero(FIT==0)[0])
    drive=2*current[:,source]
    ax,ay=point.T
    nx,ny=norm.T
    tangent=np.column_stack((-ny,nx))
    trace={}
    fields=[]
    for left,right,node_x,node_y in (
            (field['ex'],field['dx'],x,mid),(field['ey'],field['dy'],mid,x)):
        e=RegularGridInterpolator((node_y,node_x),left@drive)
        d=RegularGridInterpolator((node_y,node_x),right@drive)
        fields.append((e,d))
    fn=partial(material,spec) if coeff is None else partial(mapper,coeff)
    for sign,name in ((-1.,'in'),(1.,'out')):
        sx,sy=ax+sign*.008*nx,ay+sign*.008*ny
        evaluate=np.column_stack((sy,sx))
        e=np.column_stack([g(evaluate) for g,_ in fields])
        d=np.column_stack([g(evaluate) for _,g in fields])
        trace[f'E_n_{name}']=np.sum(e*norm,axis=1)
        trace[f'D_n_{name}']=np.sum(d*norm,axis=1)
        trace[f'E_t_{name}']=np.sum(e*tangent,axis=1)
        trace[f'P_n_{name}']=(1+.012j/f)*fn(sx,sy)*trace[f'E_n_{name}']
    return trace


def trace_metrics(trace,ds,reference=None):
    values={'D_n_jump_weak_abs':float(np.sum(abs(trace['D_n_in']-trace['D_n_out'])*ds)),
            'E_t_jump_weak_abs':float(np.sum(abs(trace['E_t_in']-trace['E_t_out'])*ds))}
    charge=trace['P_n_in']-trace['P_n_out']
    total=np.sum(ds*charge)
    values.update(charge_signed_integral=[float(total.real),float(total.imag)],
                  charge_abs_integral=float(np.sum(ds*abs(charge))))
    if reference is not None:
        for key in ('D_n_in','E_n_in'):
            values[f'{key}_relative_l2']=float(np.linalg.norm(np.sqrt(ds)*(trace[key]-reference[key]))/
                                                       np.linalg.norm(np.sqrt(ds)*reference[key]))
        charge_reference=reference['P_n_in']-reference['P_n_out']
        values['charge_relative_l2']=float(np.linalg.norm(np.sqrt(ds)*(charge-charge_reference))/
                                           np.linalg.norm(np.sqrt(ds)*charge_reference))
    return values


def cached_truth_trace(case,spec,n):
    """The offline reference field only needs one acquisition per specimen."""
    folder=HERE/'results'/'truth_trace_cache'
    folder.mkdir(exist_ok=True)
    destination=folder/f'{case}_n{n}.npz'
    with destination.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not destination.exists():
            section=section_paths(spec)
            fv=FiniteVolume(n,1.)
            field=fv.solve(partial(material,spec),samples=12,keep_field=True,polarizations=('te',))
            ref_trace=traces(fv,field,spec,section)
            np.savez_compressed(destination,xy=section[0],normal=section[1],ds=section[2],**ref_trace)
    with np.load(destination) as arrays:
        section=tuple(arrays[name] for name in ('xy','normal','ds'))
        ref_trace={key:arrays[key] for key in arrays.files if key not in ('xy','normal','ds')}
    return section,ref_trace


def replay_training(case,arm,coeff):
    """Replay the actual arm and original training grid from sealed material."""
    kind=arm.split('_')[0]
    reference=np.load(HERE/'legal'/f'{kind}_reference.npz')['empty']
    observed=np.load(HERE/'legal'/f'{case}_{kind}.npz')
    n=json.loads((HERE/'sealed'/f'{case}_{arm}.json').read_text())['inverse_n']
    predictions={}
    for f,empty in zip(FREQUENCIES[:-1],reference[:-1],strict=True):
        model=Electric(n,f,kind,arm=='te_drop')
        chi=(model.modes@coeff.ravel()).reshape(model.width,model.width)
        raw,*_=model.predict(chi,empty,'train',rtol=2e-9)
        predictions.update({f'f{f:.2f}_{key}':value for key,value in split_wave(raw,'train').items()})
    residual=np.concatenate([v-observed[k] for k,v in predictions.items()])
    arrays={f'online_predicted_{key}':value for key,value in predictions.items()}
    arrays.update({f'online_observed_{key}':observed[key] for key in predictions})
    return arrays,rms(residual)/SIGMA


def run(case,arm,ref_grids,truth_grids,budgets=None):
    start=perf_counter()
    seal=HERE/'sealed'/f'{case}_{arm}.npz'
    if not seal.exists():
        raise FileNotFoundError(seal)
    out=HERE/'results'; out.mkdir(exist_ok=True)
    close=np.load(seal)
    for budget,coeff in zip(close['budgets_s'],close['coefficients'],strict=True):
        if budgets is not None and budget not in budgets:
            continue
        dest=out/f'{case}_{arm}_{budget:g}.npz'
        metadata=dest.with_suffix('.json')
        if dest.exists() and metadata.exists():
            continue
        start,cpu=perf_counter(),process_time()
        scores,arrays={},{}
        material_metrics,axis,reconstructed,true=panel_grid(case,coeff)
        scores['material']=material_metrics
        arrays.update(axis=axis,material=reconstructed,truth=true,coefficients=coeff)
        raw_train,raw_sigma=replay_training(case,arm,coeff)
        arrays.update(raw_train)
        scores['online_training_replay_sigma']=raw_sigma
        fields=None
        native_held={}
        for i,n in enumerate(ref_grids):
            fv=[FiniteVolume(n,f) for f in FREQUENCIES]
            predictions,field=fvm_predictions(fv,n,coeff,keep_fields=i==len(ref_grids)-1)
            for kind,p in predictions.items():
                native_held[(n,kind)]=p
                for key,v in p.items():
                    arrays[f'grid{n}_{kind}_{key}']=v
                scores[f'grid{n}_{kind}']=metrics(p,HERE/'scoring',case,kind)
            if field is not None:
                fields=fv[1],field
        n0,n1=ref_grids[-2:]
        for kind in ('te','tm'):
            scores[f'{kind}_refine_sigma']={
                k:rms(v-native_held[n0,kind][k])/SIGMA for k,v in native_held[n1,kind].items()
            }
        for kind in ('te','tm'):
            known_empty=np.load(HERE/'legal'/f'{kind}_reference.npz')['empty']
            blank={f'f{f:.2f}_{key}':wave for f,z in zip(FREQUENCIES,known_empty,strict=True)
                   for key,wave in wave_blocks(z,f).items()}
            scores[f'empty_{kind}']=metrics(blank,HERE/'scoring',case,kind)
            saved=np.load(HERE/'scoring'/f'{case}_{kind}.npz')
            for k in saved.files:
                if k.startswith(('h1','h2')) or '_h1_' in k or '_h2_' in k:
                    arrays[f'{kind}_target_{k}']=saved[k]
        truth_spec=specimens()[case]
        if fields is not None:
            fv1,scored=fields
            aligned,ref_trace=cached_truth_trace(case,truth_spec,truth_grids[-1])
            x,norm,ds=aligned
            recon_trace=traces(fv1,scored,truth_spec,aligned,coeff)
            scores['interface_reference']=trace_metrics(ref_trace,ds)
            scores['interface_reconstructed_common_TE']=trace_metrics(recon_trace,ds,ref_trace)
            arrays.update(interface_xy=x,interface_normal=norm,interface_ds=ds)
            arrays.update({f'interface_truth_{key}':value for key,value in ref_trace.items()})
            arrays.update({f'interface_recon_{key}':value for key,value in recon_trace.items()})
        scores['wall_s']=perf_counter()-start
        scores['cpu_s']=process_time()-cpu
        scores['peak_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        data_tmp=dest.with_suffix('.tmp.npz')
        metadata_tmp=metadata.with_suffix('.tmp.json')
        np.savez_compressed(data_tmp,**arrays)
        metadata_tmp.write_text(json.dumps(scores,indent=2)+'\n')
        data_tmp.replace(dest)
        metadata_tmp.replace(metadata)
        print(case,arm,budget,'relative L2',round(material_metrics['relative_l2'],3),
              'H1/H2 cross sigma',[round(scores[f'grid{n1}_te']['aggregate'][part]['sigma'],2)
                                 for part in ('h1_cross','h2_cross')],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs='+',default=CASES)
    p.add_argument('--arm',nargs='+',default=ARMS)
    p.add_argument('--grid',nargs='+',type=int,default=[120,180])
    p.add_argument('--truth-grid',nargs='+',type=int,default=[320])
    p.add_argument('--budget',nargs='+',type=float)
    a=p.parse_args()
    for case in a.case:
        for arm in a.arm:
            run(case,arm,a.grid,a.truth_grid,a.budget)
