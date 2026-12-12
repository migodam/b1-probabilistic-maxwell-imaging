"""Offline checks. Each arm in a separate process for a meaningful peak RSS."""
from fit import DATA, ROOT, LEGAL, Cost, Surface, L, N, write_table, load
from volume import Voxel, occupancy, SIDE3
import argparse
import json
import numpy as np
from scipy.stats import chi2

SCORE=ROOT/'archive'/'score'
REL=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))


def ball(r):
    return (4*np.pi/3)*r**3


def material(p, truth, decoded_voxels=False):
    r,R=p[0],truth[0]
    d=np.linalg.norm(p[3:]-truth[3:])
    a,b=complex(p[1]-1,p[2]),complex(truth[1]-1,truth[2])
    total, volume=ball(R),ball(r)
    if decoded_voxels:
        # Intersection of XYZ-aligned moving cells with the true sphere.
        n,h=N,SIDE3/N
        mask=occupancy(n,r,np.zeros(3))
        volume=mask.sum()*h**3
        partial=occupancy(n,R,truth[3:]-p[3:],quadrature=16)
        common=(mask*partial).sum()*h**3
    elif d>=r+R:
        common=0.
    elif d<=abs(r-R):
        common=min(total,volume)
    else:
        common=np.pi*(R+r-d)**2*(d**2+2*d*(r+R)-3*(r-R)**2)/(12*d)
    inside=(abs(a-b)**2*common+abs(b)**2*max(total-common,0))
    outside=abs(a)**2*max(volume-common,0)
    return dict(chi_rel_l2=np.sqrt((inside+outside)/total)/abs(b),
                inside_rel_l2=np.sqrt(inside/total)/abs(b), bg_rms=np.sqrt(outside/(1-total)),
                iou=common/(total+volume-common), vol_ratio=volume/total,volume=volume,
                true_volume=total, center_error=d,radius_error=abs(r-R),
                eps_real_error=p[1]-truth[1],eps_imag_error=p[2]-truth[2],
                eps_abs_error=abs(a-b),eps_rel_error=abs(a-b)/abs(b+1))


def masks(q):
    r,c=np.indices(q['fit'].shape)
    splits={'oldpol':(c<6)&(r<14)&~q['fit'],'newtx':c>=6,'newrx':(r>=14)&(c<6)}
    assert np.array_equal(sum(splits.values()), ~q['fit'])
    return dict(fit=q['fit'],held=~q['fit'],**splits)


def err_wave(w, q, sigma):
    errors={}
    for name,mask in masks(q).items():
        count=int(mask.sum())
        errors[name+'_n']=count
        errors[name+'_noisy']=np.linalg.norm((w-q['target'])[mask])/np.sqrt(count)/sigma
        errors[name+'_true']=np.linalg.norm((w-q['target_clean'])[mask])/np.sqrt(count)/sigma
        errors[name+'_rel']=REL(w[mask], q['target_clean'][mask])
        errors[name+'_gate95']=np.sqrt(chi2.ppf(.95,2*count)/(2*count))
    return errors


def audit(arm):
    # Explicitly require both complete prediction bundles before opening labels.
    sealed={a:load(DATA/f'{a}_sealed.npz') for a in ('pmchwt','fft')}
    files=sorted(LEGAL.glob('mie_test_*_free.npz'))
    assert len(files)==12 and all(len(z)==24 for z in sealed.values())
    baseline=arm in ('pmchwt','quantized')
    if arm=='quantized':
        sealed[arm]=load(DATA/'quantized_sealed.npz')
    saved=sealed[arm]
    allwaves, scores, fixed=[], [], []
    blobs={}
    elapsed=Cost()
    for path in files:
        key=path.stem
        z=load(path)
        q=load(SCORE/path.name)
        sigma=float(z['sigma'])
        assert np.array_equal(q['target'][q['fit']],z['y'])
        truth=np.r_[q['radius'],q['eps'].real,q['eps'].imag,q['center']]
        p=saved[key+'_params']
        tick=Cost()
        if baseline:
            op=Surface(q,L)
            wave,currents,checks=op.evaluate(p,full=True)
            residual=max(checks[x] for x in ('system','interior','exterior'))
            blobs[key+'_traces']=currents
        else:
            op=Voxel(q,N,p[0])
            wave,residual=op.solve(complex(p[1],p[2]), p[3:],tol=1e-9)
        # Independent recomputation including held channels. Never select here.
        overlap=REL(wave[:14,:6],saved[key+'_fitwave'])
        assert overlap < 1e-7
        measurement=tick.read()
        labels=material(p,truth)
        if not baseline:
            labels.update({'voxel_'+k:v for k,v in material(p,truth,True).items()})
        scores.append(dict(id=key,method=arm,system=residual,refit_replay=overlap,
                           **measurement,**labels,**err_wave(wave,q,sigma)))
        blobs[key+'_wave']=wave
        blades=[(m,1) for m in (2,4,6,8,12)] if baseline else [(12,1),(16,1),(16,8),(24,1)]
        for grid,sub in blades:
            tick=Cost()
            checks={}
            if baseline:
                op=Surface(q,grid)
                prep=tick.read()
                ref,t,checks=op.evaluate(truth,full=True)
                info=dict(dof=op.dof,full=op.dof,embed=0,fft_columns=0)
            else:
                op=Voxel(q,grid,truth[0],truth[3:],quadrature=sub)
                prep=tick.read()
                ref,res=op.solve(complex(q['eps']))
                checks=dict(system=res)
                info=dict(dof=op.dof,full=3*grid**3,embed=3*op.kernel.pad**3,fft_columns=op.count)
            spent=tick.read()
            clean=q['target_clean']
            fixed.append(dict(id=key,method=arm,grid=grid,subcell=sub, **info, **checks,
                              setup_s=prep['wall_s'], **spent,clean_rel=REL(ref,clean),
                              clean_sigma=np.sqrt(np.mean(abs(ref-clean)**2))/sigma))
            blobs[f'{key}_fixed_{grid}_{sub}']=ref
        write_table(DATA/f'{arm}_fixed.csv',fixed)
        write_table(DATA/f'{arm}_scores.csv',scores)
        np.savez_compressed(DATA/f'{arm}_waves.npz',**blobs)
        print(key,arm,'fixed', [round(f['clean_rel'],6) for f in fixed[-len(blades):]],
              'held',round(scores[-1]['held_noisy'],3),'time',round(elapsed.read()['wall_s'],3),flush=True)
    (DATA/f'{arm}_audit_cost.json').write_text(json.dumps(elapsed.read(),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=('pmchwt','fft','quantized'))
    audit(ap.parse_args().arm)
