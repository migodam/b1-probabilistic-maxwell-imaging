"""Offline scoring and common-truth information audit. Never import from the acquisition loop."""
import json
from collections import Counter
from functools import lru_cache
from itertools import product
from time import perf_counter
from scipy.ndimage import label
from settings import (EV,RUN,SOURCE,POOL,manifest,stem,budget,write_json,np,
                      load_states,coded,FIT_FREQS,TARGETS,SNRS,SLOTS,ACTIVE_UPPER)
from io_utils import read,save,relative,up
from score import (material_metrics,material_reference,wave_metrics,upper_triangle,rms)
from acquire import rotate_z
from instrument import Instrument,archive
from oed import basis,tangent,prior,ld,gram,partials,empty_state,greedy
from solve import required
from contract import take_upper
from collections import defaultdict

def verify_seal():
    for cap,folder in ((16,'pred'),(40,'long')):
        seal=json.loads((RUN/(folder+'_seal.json')).read_text())
        if not seal['complete'] or seal['files']!=[folder+'/'+k+'.npz' for k in required(cap)]:
            raise RuntimeError(f'Incomplete {folder} seal')
        for path in seal['files']:
            assert (RUN/path).is_file()

def raw(label,y,measured,clean,blank,sigma,tri=True):
    if tri:
        y,measured,clean,blank=map(upper_triangle,(y,measured,clean,blank))
    out={}
    for kind,wave in [('noisy',measured),('clean',clean)]:
        tag=label+'_'+kind
        diff=rms(y-wave)
        out[tag+'_rms']=diff
        out[tag+'_relative']=relative(y,wave)
        out[tag+'_contrast_relative']=relative(y-blank,wave-blank)
        out[tag+'_over_sigma']=diff/(2**.5*sigma)
        out[tag+'_contrast_rms']=rms(wave-blank)
        if label=='h2':
            def centered(x):return x-x.mean(axis=0,keepdims=True)
            out[tag+'_modulated_error']=relative(centered(y-blank),centered(wave-blank))
    return out

def structure(name,x,fine):
    f=up(x)
    def cc(m):
        labels=label(m>=.30)[0]
        sizes=np.bincount(labels.ravel())[1:]
        return int(np.sum(sizes>=8))
    fields=dict(components_30=cc(f),reference_components_30=cc(fine),peak_contrast=x.max(),
                volume_30_cm3=(100*1.25*299792458/3.e9/24)**3*np.sum(f>=.3),
                reference_volume_30_cm3=(100*1.25*299792458/3.e9/24)**3*np.sum(fine>=.3))
    axis=(np.arange(24)-11.5)*1.25/24
    p=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1)
    if name=='eccentric_core_shell':
        high=f>=2.95
        core=fine>3.9
        shell=(1.42<=fine)&(fine<1.55)
        fields.update(core_mean_contrast=f[core].mean(),shell_mean_contrast=f[shell].mean(),
                      core_high_iou=(high&core).sum()/(high|core).sum(),core_high_volume_ratio=high.sum()/core.sum())
    if name in ('hollow_cube','graded_shell'):
        if name=='hollow_cube':
            q=rotate_z(p-[-.013,.021,-.017],.17)
            void=np.all(abs(q)<[.245,.240,.263],axis=-1)
        else:
            q=rotate_z(p-[-.024,.021,-.025],.31)
            void=np.sum(((q-[.101,-.034,.032])/[.154,.181,.133])**2,axis=-1)<1
        fields.update(void_false_fill_fraction=(f[void]>=.3).mean(),void_mean_contrast=f[void].mean())
    if name=='four_cubes':
        # Count true components captured by different connected components, irrespective of fragments.
        labels,n=label(f>=.30)
        truth,nref=label(fine>=.30)
        winners=[]
        for i in range(1,nref+1):
            counts=np.bincount(labels[truth==i],minlength=n+1)
            if counts[1:].sum()>0:winners.append(np.argmax(counts[1:])+1)
        fields.update(distinct_dominant_cubes=len(set(winners)))
    return fields

def candidate_ids(codes):
    lut={tuple(row):i for i,row in enumerate(POOL)}
    return [lut[tuple(row)] for row in codes]

def projected_info(g,sg):
    return float(ld(prior()+g.sum(axis=0)/sg**2)-ld(prior()))

def bound(g,sg,ids):
    # A tangent-space upper bound at the greedy set, for any K-subset of this pool.
    base=prior()*sg**2
    q=base+g[ids].sum(axis=0)
    opt=ld(q)-ld(base)
    margins=ld(q+g)-ld(q)
    margins[ids]=0.
    k=len(ids)
    return float(min(opt/(1-(1-1/k)**k),opt+np.sort(margins)[-k:].sum()))

def loads(codes):
    return np.array([load_states(codes,f) for f in FIT_FREQS])
def apply(state,gamma):
    return np.array([coded(row[0],ga) for row,ga in zip(state,gamma)])

def diagnostics():
    start=perf_counter()
    rows,rounds=[],[]
    empty=empty_state()
    ge=gram(empty)
    seen=0
    for name in TARGETS:
        with np.load(SOURCE/'vault'/f'{name}.npz') as v:
            truth=v['x_projected']
            state,mp=tangent(truth.ravel())
        gt=gram(state)
        for snr in SNRS:
            for k,t in SLOTS:
                sg=budget(snr,k,t,'empty')['sigma']
                with np.load(RUN/'legal'/(stem(name,snr,'oracle',k,t)+'.npz')) as oracle:
                    order=candidate_ids(oracle['codes'])
                upper=bound(gt,sg,order)
                baseline=None
                for arm in ('random','empty','cl','oracle')+(('roi','empty_pad','archive') if k==24 else ()):
                    key=stem(name,snr,arm,k,t)
                    with np.load(RUN/'legal'/(key+'.npz')) as l:
                        codes=l['codes']
                        sigma=float(l['sigma'])
                        gamma=loads(codes)
                        if arm=='archive':
                            def calc(s):
                                j=partials(s,gamma)
                                return j.transpose(0,2,1)@j
                            e=calc(empty); g=calc(state)
                        else:
                            ids=candidate_ids(codes)
                            e,g=ge[ids],gt[ids]
                            assert projected_info(g,sg)<=upper+1e-6
                        sim=Instrument(name,snr,sigma)
                        clean=sim.clean(codes)
                        fine_nom=np.array([coded(s,gam) for s,gam in zip(sim.s,gamma)])
                        coarse_nom=apply(state,gamma)
                        grid_err=rms(upper_triangle(coarse_nom-fine_nom))
                        tolerance_err=rms(upper_triangle(fine_nom-clean))
                        r=dict(key=key,target=name,snr=snr,k=k,budget_s=t,arm=arm,
                            logdet_empty=projected_info(e,sigma),logdet_truth=projected_info(g,sigma),
                            logdet_truth_static_sigma=projected_info(g,sg),
                            truth_D_upper_static_sigma=upper if arm!='archive' else '',
                            trace_truth=np.trace(np.linalg.inv(prior()+g.sum(0)/sigma**2)),
                            grid_mismatch_sigma=grid_err/(2**.5*sigma),
                            tol_mismatch_sigma=tolerance_err/(2**.5*sigma),
                            grid_rms=grid_err,tolerance_rms=tolerance_err,
                            projected_residual=max(m[3] for m in state))
                        if arm in ('cl','roi'):
                            # A same-dwell fixed sequence for every prefix. Use original empty CPU design if stored.
                            if k==24:
                                with np.load(RUN/'legal'/(stem(name,snr,'empty_pad',k,t)+'.npz')) as ref:
                                    pad=candidate_ids(ref['codes'])
                                    assert np.array_equal(l['y'][:,:8],ref['y'][:,:8])
                            else:
                                pad=greedy(ge,sigma,[],k)[0]
                            assert pad[:8]==ids[:8]
                            r['overlap_pad_later']=len(set(ids[8:]) & set(pad[8:]))
                            for h,obs in enumerate(range(8,k,4)):
                                x=l['x_history'][h]
                                seen+=1
                                P=prior()*sigma**2+g[:obs].sum(0)
                                actual=ld(P+g[obs:obs+4].sum(0))-ld(P)
                                static=ld(P+gt[pad[obs:obs+4]].sum(0))-ld(P)
                                # Compare against an exact greedy choice at the true chart after the same observations.
                                nonrep=[i for i in pad if i not in ids[:obs]][:4]
                                assert len(nonrep)==4
                                remaining=ld(P+gt[nonrep].sum(0))-ld(P)
                                _,_,_,optimal=greedy(gt,sigma,ids[:obs],4)
                                clock={s:float(l[s][h]) for s in ('round_s','round_cpu_s','update_s',
                                    'field_s','tangent_s','greedy_s','mvp','residual','update_status',
                                    'update_iterations','bands')}
                                rounds.append(dict(key=key,target=name,snr=snr,arm=arm,k=k,budget_s=t,
                                    prefix=obs,estimate_rel_l2=relative(x,truth),**clock,
                                    batch_ids=' '.join(map(str,ids[obs:obs+4])),predicted_gain=l['gains'][h].sum(),
                                    predicted_unit='nat_logdet' if arm=='cl' else 'weighted_trace_drop',
                                    truth_D_gain=actual,fixed_given_cl_D_gain=static,fixed_distinct_D_gain=remaining,
                                    fixed_prefix_overlap=len(set(pad[obs:obs+4]) & set(ids[:obs])),
                                    oracle_given_cl_D_gain=sum(optimal),
                                    posterior_trace_before=np.trace(l['post_before'][h]),
                                    posterior_trace_after=np.trace(l['post_after'][h])))
                        rows.append(r)
        print('diagnostics',name,round(perf_counter()-start,2),flush=True)
    assert seen==168
    save(EV/'truth_information.csv',rows)
    save(EV/'decisions.csv',rounds)

def scores(extra=False):
    chosen=[]
    if extra:
        from extend_open import additional
        chosen=additional()
        seal=json.loads((RUN/'extra_seal.json').read_text())
        assert seal['complete'] and seal['files']==['long/'+k+'.npz' for k in chosen]
    inputs={d['key']:d for d in read(EV/'truth_information.csv')}
    stat=Counter()
    output=[]
    for name in TARGETS:
        with np.load(SOURCE/'vault'/f'{name}.npz') as v:
            x0=v['x_projected']; xf=v['x_fine']
            ref=material_reference(x0,xf)
            for m in manifest():
                if m[0]!=name:continue
                _,snr,arm,k,t=m
                key=stem(*m)
                if extra and key not in chosen:continue
                with np.load(RUN/'legal'/(key+'.npz')) as l:
                    y=l['y']; codes=l['codes']; sigma=float(l['sigma'])
                    assert len(set(map(tuple,codes)))==k
                    b=budget(snr,k,t,arm)
                    sim=Instrument(name,snr,sigma)
                    yy=sim.read(codes)
                    clean=sim.clean(codes)
                    old,z,oldsg=archive(name,snr)
                    if arm=='archive':
                        assert np.array_equal(y,z) and np.array_equal(old,codes)
                    assert np.max(abs(yy-y))<1e-12
                    st=coded
                    blank=np.array([coded(w[0],load_states(codes,f,sim.tol)) for w,f in zip(empty_state(),FIT_FREQS)])
                    assert abs(b['overhead_s']+b['hold_s']+16*k*float(l['dwell_s'])-t)<1e-10
                    r=dict(inputs[key],**b,decision_s=float(l['online_s']),decision_cpu_s=float(l['online_cpu_s']),
                           overrun_s=float(np.maximum(0,l['round_s']-2).sum()) if 'round_s' in l else 0.,
                           acquisition_ok=not bool(l['timeout']),replay_max_abs=np.max(abs(yy-y)))
                for cap,folder in ((16,'pred'),(40,'long')):
                    if extra and cap==16:continue
                    if not extra and cap==40 and key not in required(40):continue
                    with np.load(RUN/folder/(key+'.npz')) as pred:
                        a=r.copy(); x=pred['x']
                        a.update(cap=cap,**material_metrics(x,x0,xf,ref),**structure(name,x,xf),
                            rel_l2_at8=relative(pred['x8'],x0),x8_at=int(pred['x8_eval']))
                        for f in ('fit_s','predict_s','setup_s','fit_cpu_s','predict_cpu_s','cpu_s','nfev','mvp',
                                  'fit_rhs','predict_rhs','max_resid','objective','optimality','status','stop','train_rms_sigma'):
                            a[f]=pred[f].item()
                        a['accepted']=int(pred['trial_accepted'].sum())
                        a['end_to_end_s']=t+a['overrun_s']+a['fit_s']+a['predict_s']
                        a['fit_late']=False
                        a['train_remap_error']=np.max(abs(pred['train_pred']-np.stack(
                            [coded(s,g) for s,g in zip(pred['s_fit'],loads(codes))])))
                        assert a['train_remap_error']<1e-10
                        a.update(raw('train',pred['train_pred'],y,clean,blank,sigma))
                        for lab in ('h1','h2'):
                            u=(pred[lab],v[f'{lab}_{snr}'],v[lab+'_clean'],v[lab+'_blank'],float(v[f'{lab}_sigma_{snr}']))
                            a.update(wave_metrics(lab,*u))
                            a.update(raw(lab,*u,tri=lab=='h2'))
                            assert abs(a[lab+'_contrast_relative']-a[lab+'_noisy_contrast_relative'])<1e-10
                        output.append(a);stat[cap]+=1
    if extra:
        assert stat=={40:60}
        save(EV/'additional.csv',output)
    else:
        assert stat=={16:276,40:36}
        save(EV/'objects.csv',[r for r in output if r['cap']==16])
        save(EV/'long.csv',[r for r in output if r['cap']==40])
    checks=dict(n=len(output),h1_total=sum(r['h1_count'] for r in output),h2_total=sum(r['h2_count'] for r in output),
                max_mismatch=max(r['replay_max_abs'] for r in output),max_remap=max(r['train_remap_error'] for r in output),
                max_residual=max(r['max_resid'] for r in output),
                timeout=sum(not r['acquisition_ok'] for r in output),stop=Counter(r['stop'] for r in output))
    write_json(EV/('additional_checks.json' if extra else 'score_checks.json'),checks)
    print(checks)
if __name__=='__main__':
    import sys
    verify_seal()
    if '--extra-only' not in sys.argv:
        diagnostics()
        scores()
    scores(True)
