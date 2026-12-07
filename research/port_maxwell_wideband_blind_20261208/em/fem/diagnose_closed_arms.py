"""Offline four-arm replay. Reads held outcomes only for jointly sealed endpoints."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2
from blind_models import CENTER,OBS_BLOCKS,Chart,SIGMA,apply_load,make_array,tensor_nodes,upper_indices
from acquisition import make_fixture
from invert_blind import ARMS, Problem, load_packet

def rms(v):
    return float(np.linalg.norm(v)/(SIGMA*np.sqrt(v.size)))

def radius(count,alpha):
    return float(np.sqrt(chi2.ppf(1-alpha,2*count)/(2*count)))

def norm_terms(a,b):
    product=float(np.vdot(a,b).real/(SIGMA**2*a.size))
    return dict(fixed_material_operator_rms=rms(a),reestimated_material_rms=rms(b),
                twice_real_cross=2*product,combined_rms=rms(a+b),
                squared_identity_max_defect=abs(rms(a+b)**2-rms(a)**2-rms(b)**2-2*product))

def load_closed(pred,score,sample):
    pp={a:pred/f'{sample}__{a}.npz' for a in ARMS}
    sp={a:score/f'{sample}__{a}__held.npz' for a in ARMS}
    missing=[str(p) for p in [*pp.values(),*sp.values()] if not p.is_file()]
    if missing:
        raise ValueError('Four sealed endpoints and all four scored prediction files are required: '+', '.join(missing))
    materials={}
    for arm,path in pp.items():
        with np.load(path,allow_pickle=False) as z:
            if str(z['arm'])!=arm or str(z['observation_id'])!=sample: raise ValueError('endpoint ID mismatch')
            materials[arm]=(z['material'].copy(),str(z['chart']) if 'chart' in z else 'centered',int(z['stage_grids'][-1]))
    held={}
    for arm,path in sp.items():
        with np.load(path,allow_pickle=False) as z:
            held[arm]={k:z[k] for k in z.files}
    return materials,held

def training_replay(data,sample,models,grids,scheme,workers,eps):
    with np.load(data/'legal'/f'{sample}.npz') as z:
        obs={k:z[k] for k in OBS_BLOCKS[:3]}
        array=make_array(float(z['gap']),float(z['loss']),float(z['reference']))
        tuner=bool(z['fixed_tuner'])
        if not np.isclose(float(z['sigma']),SIGMA): raise ValueError('noise contract mismatch')
    previous={};records={a:{} for a in ARMS}
    for n in grids:
        for name in OBS_BLOCKS[:3]:
            fx=make_fixture(n,array,name,scheme,workers,fixed_tuner=tuner)
            i,j=upper_indices(fx.array,name)
            masks={'co':fx.array.polarization[i]==fx.array.polarization[j],
                   'cross':fx.array.polarization[i]!=fx.array.polarization[j]}
            for arm,(m,version,_) in models.items():
                chart=Chart(fx.points,version)
                dz,_,linear_error,_=fx.state(chart.evaluate(m,fx.frequency),tolerance=2e-9)
                wave=apply_load(fx.background,dz,fx.array,name,'full')[0][:,i,j]
                if wave.shape!=obs[name].shape: raise ValueError('legal data shape differs from replay geometry')
                for group,x in masks.items():
                    # Each load remains a separate gate; use one simultaneous Bonferroni family per sample.
                    for k in range(len(wave)):
                        key=f'{name}_{group}_load{k}'
                        w=wave[k,x]
                        e=rms(w-obs[name][k,x])
                        r=radius(w.size,.05/(len(OBS_BLOCKS[:3])*len(masks)*len(wave)))
                        last=previous.get((arm,key))
                        diff=None if last is None else rms(w-last)
                        records[arm][key]=dict(noisy_residual_rms=e,simultaneous_noise_radius=r,mesh_difference=diff,
                            inside_with_assumed_forward_error=(diff is not None and diff<=eps and e+eps<=r),
                            max_equation_residual=float(linear_error))
                        previous[(arm,key)]=w
    return records

def kkt_probe(data,predictions,sample,models,workers):
    out={}
    for arm,(m,variant,n) in models.items():
        packet=load_packet(data,sample,arm,True)
        array=make_array(float(packet['gap']),float(packet['loss']),float(packet['reference']))
        fxs={b:make_fixture(n,array,b,'pulse',workers,fixed_tuner=bool(packet['fixed_tuner'])) for b in OBS_BLOCKS[:3]}
        p=Problem(fxs,packet,arm,variant)
        state=p.raw_state(m); j,r=p.tangent(m,state)
        phi,g,h=p.regularizer(m); gradient=j.T@r+g
        diag=np.maximum(np.sum(j*j,axis=0)+np.diag(h),.45)
        motion=np.clip(m-gradient/diag,p.low,p.high)-m
        value,ms=p.value(m,state)
        path=predictions/f'{sample}__{arm}.npz'
        with np.load(path) as stored: recorded_train=float(stored['training_rms_sigma'])
        stages=json.loads(path.with_suffix('.json').read_text())
        last=next(v for v in reversed(stages[-1]['trace']) if v['accepted'])
        recorded_objective=float(last['value'])
        replay_matches=abs(np.sqrt(ms)-recorded_train)<1e-3 and abs(value-recorded_objective)<=max(1e-3,1e-4*abs(recorded_objective))
        row=dict(recorded_training_rms=recorded_train,replay_training_rms=float(np.sqrt(ms)),recorded_objective=recorded_objective,same_endpoint_replay=bool(replay_matches),grid=n,scaled_projected_gradient=float(np.linalg.norm(np.sqrt(diag)*motion)),
                 regularizer=float(phi),objective=float(value))
        for s in (1.,.5,.25,.125,.0625,.03125,.015625):
            m1=m+s*motion
            if not np.any(m1!=m): break
            q=p.raw_state(m1,state)
            v,train=p.value(m1,q)
            if v<value:
                row.update(verified_same_objective_decrease=float(value-v),step_scale=s,post_train_rms=float(np.sqrt(train)))
                break
        out[arm]=row
    return out

def trace_floor(data,score,sample,variants):
    """Unconstrained scalar trace projection gives a conservative Frobenius material lower bound."""
    from phantoms import profile
    with np.load(score/f'{sample}__fields.npz') as archive:
        grid=archive['grid']; saved=archive['iso_truth']
    with np.load(data/'sealed'/f'{sample}.npz') as archive:
        truth_spec={k[6:]:archive[k] for k in archive.files if k.startswith('truth_')}
    points=np.stack(np.meshgrid(grid,grid,grid,indexing='ij'),axis=-1).reshape(-1,3)+CENTER
    tensor=profile(points,truth_spec)
    a=np.trace(tensor,axis1=1,axis2=2).reshape(saved.shape)/3
    if not np.allclose(a,saved,rtol=1e-11,atol=1e-11): raise ValueError('score-truth trace grid mismatch')
    out={}
    for variant in variants:
        n=Chart.nodes_for(variant); size=len(grid)
        fitted=a.copy(); spectra=[]
        for axis in range(3):
            samples=np.broadcast_to(CENTER,(size,3)).copy(); samples[:,axis]+=grid
            basis=tensor_nodes(samples,n,variant).reshape(size,n,n,n)
            other=tuple(k+1 for k in range(3) if k!=axis)
            basis=basis.sum(axis=other)
            u,sv,_=np.linalg.svd(basis,full_matrices=False)
            if sv[-1]<sv[0]*1e-11: raise ValueError('scalar trace projection basis nearly rank deficient')
            spectra.append([float(sv[-1]),float(sv[0])])
            fitted=np.moveaxis(np.tensordot(u@(u.T),fitted,axes=(1,axis)),0,axis)
        residual=np.linalg.norm(fitted-a)
        out[variant]=dict(scalar_basis_dimension=n**3,one_axis_singular_ranges=spectra,
            best_unconstrained_trace_relative=float(residual/np.linalg.norm(a)),
            legal_full_tensor_relative_lower_bound=float(np.sqrt(3)*residual/np.linalg.norm(tensor)),
            evaluation_grid=int(size))
    return out

def audit(args):
    models,held=load_closed(args.predictions,args.scores,args.sample)
    doc={'observation_id':args.sample,'sigma':SIGMA,'conditional_uniform_forward_error_rms':args.eps,'blocks':{}}
    train=training_replay(args.data,args.sample,models,args.train_grids,args.scheme,args.workers,args.eps) if args.train_grids else None
    if train: doc['full_operator_training']=train
    if args.basis_floor: doc['sampled_material_trace_lower_bound']=trace_floor(args.data,args.scores,args.sample,args.basis_variants or sorted({m[1] for m in models.values()}))
    if args.kkt: doc['terminal_objective_probe']=kkt_probe(args.data,args.predictions,args.sample,models,args.workers)
    summary=json.loads((args.scores/'summary.json').read_text())[args.sample]
    for name in ('H1','H2'):
        base=held['full'][name+'_common_wave']; obs=held['full'][name+'_observed'];truth=held['full'][name+'_fine_reference']
        rows={};witness=[]
        for arm,v in held.items():
            if not np.array_equal(v[name+'_observed'],obs) or not np.array_equal(v[name+'_fine_reference'],truth):
                raise ValueError('nonpaired held measurements')
            own=v[name+'_model_wave'];phys=v[name+'_common_wave']
            rows[arm]={**norm_terms(own-phys,phys-base),'own_clean_rms':rms(own-truth),'full_clean_rms':rms(phys-truth),
                       'own_observed_rms':rms(own-obs),'full_observed_rms':rms(phys-obs)}
        if train:
            for a,b in combinations(ARMS,2):
                x=held[a][name+'_common_wave'];y=held[b][name+'_common_wave']
                d=rms(x-y)
                g1=summary[a]['held_waves'][name]['common_physics_grid_sigma']
                g2=summary[b]['held_waves'][name]['common_physics_grid_sigma']
                r=radius(x.size,.05/2)
                for mask in ('all','co_only'):
                    passed=all(t['inside_with_assumed_forward_error'] for k in train[a] if mask=='all' or '_co_' in k for t in (train[a][k],train[b][k]))
                    witness.append(dict(first=a,second=b,training_mask=mask,both_training_feasible=passed,
                        held_diameter_rms=d,individual_prediction_radius=r,both_held_mesh_pass=max(g1,g2)<=args.eps,
                        conditional_separated_pair=bool(passed and max(g1,g2)<=args.eps and d-2*args.eps>2*r)))
        doc['blocks'][name]={'mechanism_by_endpoint':rows,'pairs':witness}
    return doc

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['data','predictions','scores','out']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--sample',required=True)
    p.add_argument('--eps',type=float,default=.25)
    p.add_argument('--train-grids',type=int,nargs='+')
    p.add_argument('--scheme',default='spectral',choices=['spectral','spectral_surface','pulse'])
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--kkt',action='store_true')
    p.add_argument('--basis-floor',action='store_true')
    p.add_argument('--basis-variants',nargs='+',choices=['centered','normalized','clamped'])
    a=p.parse_args()
    if a.train_grids and (len(a.train_grids)<2 or sorted(set(a.train_grids))!=a.train_grids):p.error('--train-grids needs two or more increasing independent replay levels')
    a.out.write_text(json.dumps(audit(a),indent=2)+'\n')
