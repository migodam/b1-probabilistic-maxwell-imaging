"""Offline only. Recompute metrics, aligned orientation, and explicit ambiguity witnesses."""
import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from solve_rf import INPUT,PRED,HERE,write,conditions,predict
from geometry import J,T,lft,sym
from native_baseline import Chart
from finite_chart import trigger,repair
import numpy as np
from numpy.linalg import norm, inv


def rel(a,b):
    return 100*norm(a-b)/max(norm(b),1e-30)


def scattering(u):
    e=np.eye(len(u))
    return (e-u)@inv(e+u)


def lap(x):
    return np.diag(x.sum(1))-x


def evaluate_sign(y,truth,C,s,L):
    # This comparison is defined only when an independent exact -2 chart is known.
    # G fixes the closest true per-column orientation of the unsigned D block.
    n=len(s)
    Z=truth['frame'][n:,n:]/np.sqrt(2.)
    alignment=(np.conj(Z)*L).sum(0).real
    strength=abs(alignment)/(norm(Z,axis=0)*norm(L,axis=0))
    sign=np.where(alignment>=0,1.,-1.)
    wrong=min(sum(s!=sign),sum(s!=-sign))
    C0=abs(y[-1])**2
    np.fill_diagonal(C0,0.)
    C0[C0<1.e-20]=0.
    delta=C*sign[:,None]*sign-C0
    perturb=norm(lap(delta),2)
    gap=np.linalg.eigvalsh(lap(C0))[1]
    bound=perturb<gap-1e-10
    # Exact positive-subgraph test via effective resistance. Eigenvalues
    # are evaluated offline in the known reference orientation.
    oriented=delta+C0
    pos=lap(np.maximum(oriented,0))
    i,j=np.where(np.triu(oriented,1)<-1.e-14)
    strength_gap=np.linalg.eigvalsh(pos)[1]
    if strength_gap<1.e-10: rho=np.inf
    elif len(i)==0: rho=0.
    else:
        B=(np.eye(n)[i]-np.eye(n)[j]).T*np.sqrt(-oriented[i,j])
        K=B.T@np.linalg.solve(pos+np.ones((n,n))/n,B)
        rho=np.linalg.eigvalsh(sym(K))[-1]
    sharp=rho<1.-1.e-8
    if bound or sharp:
        assert wrong==0
    return dict(noiseless_gap=gap,perturbation=perturb,gap_sufficient=int(bound),
        resistance_rho=rho,resistance_sufficient=int(sharp),
        correct_orientation=int(wrong==0),wrong_signs=wrong,min_alignment=min(strength))


def score_one(run,y,w,info,gt,out,eps,replay=None):
    tag=f"{run['idx']}_{run['method']}_"
    M=out[tag+'M'];uh=out[tag+'u'];wh=out[tag+'h']
    u,h=gt['u'],gt['held']
    direct=replay is not None
    if direct:
        original_u=uh; original_h=wh
        uh=replay[tag+'u'];wh=replay[tag+'h']
        M=Chart(*(replay[tag+k] for k in ('a','k','q')))
    uu,hh=predict(M,w,y,info)
    assert rel(uu,uh)<1e-6 and rel(hh,wh)<1.e-6
    n=len(u)
    err=rel(scattering(uh),scattering(u)) if 'series' in info else rel(uh,u)
    held=np.atleast_1d(100*norm(wh-h,axis=(-2,-1))/norm(h,axis=(-2,-1)))
    result=dict(held_pct=max(held),joint_held_pct=rel(wh,h),parameter_pct=err,
        wave_snr_db=20*np.log10(norm(w[:-1]-eps[:-1])/norm(eps[:-1])),
        last_snr_db=20*np.log10(norm(w[-1]-w[0]-eps[-1]+eps[0])/norm(eps[-1]-eps[0])),
        **{f'hold{k+1}_pct':x for k,x in enumerate(held)})
    if run['method']=='native_ring':
        t=inv(M)
        before=lft(t,w[0]);after=lft(t,w[-1])
        result.update(native_raw_parameter_pct=rel(after-before,u),
                      native_raw_held_pct=rel(lft(M,after+info['h']),h))
    if direct:
        orig=rel(scattering(original_u),scattering(u)) if 'series' in info else rel(original_u,u)
        hh_old=100*norm(original_h-h,axis=(-2,-1))/norm(h,axis=(-2,-1))
        result.update(uncorrected_held_pct=np.max(hh_old),uncorrected_parameter_pct=orig)
    if 'series' in info:
        a=-M.inverse(w[-1]) if direct else -sym(lft(inv(M),w[-1]))
        result.update(root_residual=norm(uh@uh-a@uh-a/info['series'][0,0])/max(norm(uh@uh),1e-30),
                      min_conductance=np.linalg.eigvalsh((uh+uh.T.conj())*.5)[0])
    if 'parentU' in gt and run['noise_multiplier']=='1' and run['nominal']=='1':
        ref=gt['parentU']
        result.update(archive_held_pct=rel(gt['parentW'],h),
          archive_parameter_pct=rel(scattering(ref),scattering(u)) if 'series' in info else rel(ref,u))
    if tag+'trace' in out:
        trace=out[tag+'trace']
        assert np.all(np.diff(trace)<0)
        assert abs(trace[-1]-float(run['native_train_error' if direct else 'train_error']))<1e-6*max(norm(w),1)
    if run['method']=='sp_sdp':
        if 'frame' in gt:
            result.update(evaluate_sign(y,gt,out[tag+'C'],out[tag+'s'],out[tag+'L']))
        if run['graph']=='split':
            # One component may be negated. Use an exact witness from the true
            # chart so that optimization errors cannot create the ambiguity.
            signs=np.ones(n); signs[1:n//2+1]=-1
            D=np.diag(signs)
            trueM=gt['frame']
            flipped=trueM*np.tile(signs,2)
            gap=rel(lft(flipped,y),lft(trueM,y))
            assert gap<1e-8
            extra=info['h'].copy()
            e=np.eye(n)[0]-np.eye(n)[1]
            extra+=(.16-.04j)*np.outer(e,e)
            other=0 if n==4 else D@u@D
            check=0 if n==4 else u
            cross=rel(lft(flipped,other+extra),lft(trueM,check+extra))
            if n==64:
                assert rel(lft(flipped,D@u@D),lft(trueM,u))<1.e-8
            result.update(split_cross_held_pct=cross,split_train_difference_pct=gap,split_u_difference_pct=rel(D@u@D,u),
                split_held_difference_pct=rel(lft(flipped,(0 if n==4 else D@u@D)+info['h']),h))
    return result


def collect(name):
    with (PRED/(name+'_runs.csv')).open() as f:
        rows=list(csv.DictReader(f))
    repairs={}
    if any(trigger(r) for r in rows):
        f=PRED/(name+'_direct.csv')
        if not f.exists():
            repair(name)
        with f.open() as stream:
            for rr in csv.DictReader(stream):
                repairs[rr['observation_id'],rr['idx'],rr['method']]=rr
    for obs,group in groupby(rows,lambda x:x['observation_id']):
        source=INPUT/(obs+'.npz')
        cases=list(conditions(source))
        with np.load(INPUT/(obs+'_truth.npz')) as t, np.load(PRED/(obs+'.npz')) as p:
            truth=dict(t)
            with np.load(source) as x: eps=x['eps']
            direct=PRED/('direct_'+obs+'.npz')
            replay=None
            if direct.exists():
                with np.load(direct) as d: replay=dict(d)
            for r in group:
                if r['status']!='ok':continue
                ident,y,w,info=cases[int(r['idx'])]
                assert all(str(ident[k])==r[k] for k in ident)
                if name in ('pmhw09','fault'):
                    k=ident['bin'];gt={key:a[k] for key,a in truth.items()};z=eps[k]
                else:
                    gt=truth;z=eps
                need=trigger(r)
                if need:
                    rep=repairs[obs,r['idx'],r['method']]
                    for key in ('repeat_s','repeat_cpu_s','native_train_error'):
                        r[key]=rep[key]
                r.update(score_one(r,y,w,info,gt,p,z*ident['noise_multiplier'],replay if need else None))
    return rows


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        freq=r['frequency_ghz'] if r['family']=='array64' else 'all'
        groups[(r['family'],freq,r['graph'],r['noise_multiplier'],r['method'])].append(r)
    result=[]
    for (family,freq,graph,mult,method),rr in groups.items():
        a=[r for r in rr if r['status']=='ok']
        rec=dict(family=family,frequency_ghz=freq,graph=graph,noise=mult,method=method,
             objects=len(set(r['dut'] for r in rr)),rows=len(rr),failed=len(rr)-len(a),
             caps=sum(r['stop'] in ('cap','native_0') for r in rr),wall_s=sum(float(r['seconds']) for r in rr))
        for key in ('held_pct','joint_held_pct','parameter_pct','seconds','frame_cond','constraint_defect',
             'cond_sp','cond_eu','lsmr_condition','wave_snr_db','last_snr_db','train_error',
             'archive_held_pct','archive_parameter_pct','cert_gap','noiseless_gap','perturbation',
             'spectral_loss','split_held_difference_pct','split_u_difference_pct'):
            v=[float(r[key]) for r in a if r.get(key,'')!='' and np.isfinite(float(r[key]))]
            if not v:continue
            rec.update({key+'_med':np.median(v),key+'_max':max(v)})
            if key in ('parameter_pct','held_pct'):
                means=[np.median([r[key] for r in a if r['dut']==d]) for d in set(r['dut'] for r in a)]
                rec[key+'_object_med']=np.median(means)
        for key in ('cert_unique','correct_orientation','gap_sufficient','resistance_sufficient','cert_psd'):
            if a and a[0].get(key,'')!='':rec[key+'_count']=sum(int(r[key]) for r in a)
        result.append(rec)
    return result


if __name__=='__main__':
    data=[]
    for family in ('array','c2','pmhw09','fault'):
        r=collect(family)
        data.extend(r); print(family,len(r))
    write(data,HERE/'results.csv')
    write(summarize(data),HERE/'summary.csv')
