"""B. Offline scorer. Opens source vaults only after the endpoint set and risk forecasts close."""
from b_seal import *
import shutil
from scipy.stats import binomtest

SIG = np.sqrt(2.)*bridge.HOLDOUT_SIGMA
OUTPUT = Path(os.getenv('PM_B_RESULTS',str(HERE)))

def per(obj,key='rel_l2'):
    return np.array([r[key] for r in obj],float)

def paired(u,b,key='rel_l2'):
    assert [r['object_id'] for r in u]==[r['object_id'] for r in b]
    delta = per(u,key)-per(b,key)
    return np.median(delta),int((delta<0).sum()),int((delta>0).sum())

def summary(rows):
    result=[]
    for budget in ('wall12','work45'):
        for case,arms in ARMS.items():
            block=[r for r in rows if r['budget']==budget and r['case']==case]
            def method(a):
                group=sorted((r for r in block if r['arm']==a),key=lambda r:r['object_id'])
                assert len(group)==6
                return group
            for arm in arms:
                u=method(arm)
                r=dict(case=case,arm=arm,budget=budget,n=6,cutoffs=sum(a['prefix_fallback'] for a in u),
                       nfev45=int((per(u,'nfev')==45).sum()),pass_045=int((per(u)<=.45).sum()),
                       pass_042=int((per(u)<.42).sum()))
                for key in ['rel_l2','fine_rel_l2','iou','inside_rel_l2','bg_rms','volume_ratio',
                            'fine_inside_rel_l2','fine_bg_rms','fine_volume_ratio','h1_noisy_sigma','h2_noisy_sigma',
                            'h1_clean_sigma','h2_clean_sigma','train_noisy_sigma','train_clean_sigma',
                            'seconds','process_cpu_seconds','nfev','holdout_s']:
                    values=per(u,key)
                    r[key]=np.median(values)
                    if key in ('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma'):
                        r[key+'_q25'],r[key+'_q75']=np.percentile(values,[25,75])
                for comp in ('v8','restart'):
                    for key in ('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma'):
                        med,nwin,nloss=paired(u,method(comp),key)
                        r[f'{key}_delta_vs_{comp}']=med
                        r[f'{key}_wins_vs_{comp}']=nwin
                        if (case,arm,key,comp)==('switch_error_16','fgls','rel_l2','v8'):
                            r['p_primary_sign']=binomtest(nwin,nwin+nloss).pvalue if nwin+nloss>0 else 1.
                result.append(r)
    return result

def full(c,i,a):
    vals,r=read(c,i,a)
    return read(c,i,a,True) if r['prefix_fallback'] else (vals,r)

def forecast_comparison(parent,truth,conf):
    p=packet('switch_error_16')
    pred=list(csv.DictReader((OUT/'b_predict.csv').open()))
    rows=[]
    for i in range(6):
        v,r=full('switch_error_16',i,'v8')
        exact,_=full('paired_16',i,'v8')
        diff=v['x']-exact['x']
        plane,_=bridge._fit_native_plane(p,i)
        S=parent['s_target_scoring'][i]
        a,g=p['active'],p['gamma_characterized'][i]
        q=load(S,a,g)[0]
        q0=load(S,a,parent['gamma_true'][i])[0]
        w,w0=plane.predict(q)[0],plane.predict(q0)[0]
        eta=inv._real(upper(w0-parent['target_clean'][i]))
        gam=inv._real(upper(w-w0))
        gerr=parent['gamma_defined_amplitude_error'][i].ravel() / AMP
        pherr=np.deg2rad(parent['gamma_defined_phase_error_deg'][i].ravel()) / PHI
        z=np.r_[gerr,pherr]
        np.testing.assert_allclose(corrected(g,p['codes'],z),parent['gamma_true'][i],rtol=1e-11,atol=1e-13)
        lin=-gamma_jac(S,a,g,p['codes'],plane,q)@z
        pilot,_=full('switch_error_16',i,'fgls')
        S0=pilot['warm_S']
        legal=-gamma_jac(S0,a,g,p['codes'],plane,load(S0,a,g)[0])@z
        sigma=np.sqrt(len(eta))*p['target_sigma_real']
        nrm=lambda y:float(np.linalg.norm(y)/sigma)
        def cos(u,v):
            return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)))
        qtrue=truth[i].ravel()
        de=exact['x']-qtrue
        errratio=np.linalg.norm(diff)/np.linalg.norm(qtrue)
        area=2*de@diff/(qtrue@qtrue)
        assert pred[i]['object_id']==str(p['objects'][i])
        row=dict(parent_observation_id=conf['observation_ids'][i],object_id=str(p['objects'][i]),
                 eta_realized_sigma=nrm(eta),gamma_realized_sigma=nrm(gam),
                 total_realized_sigma=nrm(gam+eta),eta_gamma_cosine=cos(eta,gam),
                 gamma_first_order_realized_sigma=nrm(lin),
                 gamma_pilot_first_order_realized_sigma=nrm(legal),
                 gamma_linearization_rel=difference(lin,gam),gamma_pilot_linearization_rel=difference(legal,gam),
                 predicted_eta_sigma=float(pred[i]['eta_wave_sigma']),
                 predicted_gamma_sigma=float(pred[i]['gamma_wave_sigma']),
                 predicted_total_sigma=np.hypot(float(pred[i]['eta_wave_sigma']),float(pred[i]['gamma_wave_sigma'])),
                 l2_actual_change_rel_truth=errratio,l2_actual_change_abs=np.linalg.norm(diff),
                 l2_predicted_change_abs=float(pred[i]['restart_map_gamma_rms_abs']),
                 l2_predicted_change_rel_pilot=float(pred[i]['restart_map_gamma_rms_rel']),
                 l2_error_cross_term=area,l2_decomposed=np.sqrt((de@de)/(qtrue@qtrue)+errratio**2+area))
        rows.append(row)
    return rows

def solve():
    t,cpu0=wall(),cpu()
    seal=json.loads((OUT/'b_seal.json').read_text())
    assert seal['fits']==len(jobs()) and seal['forecast']==6
    for case,i,arm in jobs():
        assert path(case,arm,i).is_file()
    OUTPUT.mkdir(exist_ok=True,parents=True)
    conf,model=prepare_model()
    parent=bridge._read_npz(E.ARCHIVE/'bridge_sealed.npz')
    src=bridge._read_npz(bridge._source_path(conf)/'sealed.npz')
    scorer=bridge._HoldoutScorer(conf,src)
    prior_results=list(csv.DictReader((SOURCE/'evidence/e_closed75_phasor_endpoints.csv').open()))
    forecasts=forecast_comparison(parent,src['truth'],conf)
    rows=[]
    data={k:[] for k in ('x','S','prediction','h1','h2','z','key','i')}
    audits=[]
    for case,i,arm in jobs():
        p=packet(case)
        sig=np.sqrt(2.)*float(p['target_sigma_real'])
        vol=bridge._cell_volume(p)
        v,r=read(case,i,arm)
        for repeat in range(1+int(r['prefix_fallback'])):
            if repeat:
                v,r=read(case,i,arm,True)
            identity=f'{case}:{arm}:{i}:{repeat}'
            x=v['x'].reshape(6,6,6)
            truth=src['truth'][i]
            fine=src['truth_fine'][i]
            assert fine.shape==(12,12,12) and np.all((x>=0)&(x<=4))
            xf=x.repeat(2,0).repeat(2,1).repeat(2,2)
            fine_metrics={'fine_'+k:t for k,t in bridge.material_metrics(xf,fine,vol/8.).items()}
            train=bridge.material_metrics(x,truth,vol)
            train['train_noisy_sigma']=bridge.rms(upper(v['prediction']-p['target_raw'][i]))/sig
            train['train_clean_sigma']=bridge.rms(upper(v['prediction']-parent['target_clean'][i]))/sig
            t0=wall()
            h1,h2=scorer.predict(x)
            elapsed=wall()-t0
            hold={**bridge.holdout_metrics('h1',h1,src,i),**bridge.holdout_metrics('h2',h2,src,i,triangle=True)}
            for key in ('h1_clean','h2_clean','h1_noisy','h2_noisy'):
                hold[key+'_sigma']=hold[key+'_rms']/SIG
            for k,arr in dict(x=x,S=v['S'],prediction=v['prediction'],h1=h1,h2=h2,key=identity,i=i,
                     z=v['z'] if arm=='joint' else np.zeros(48)).items():
                data[k].append(arr)
            result={k:t for k,t in r.items() if k!='trace'}
            full_run=not r['prefix_fallback']
            result.update(key=identity,parent_observation_id=conf['observation_ids'][i],holdout_s=elapsed,
                    target_sigma_complex=sig,holdout_sigma_complex=SIG,**train,**fine_metrics,**hold)
            if not repeat:
                rows.append(dict(result,budget='wall12'))
            if full_run:
                rows.append(dict(result,budget='work45'))
            # Independent physical re-evaluation of the 6^3 estimate and raw instrument waves.
            Z,_=model.model.forward(x,audit=True)
            S,_=z_to_s(Z+model.offset)
            a,g=p['active'],p['gamma_characterized'][i]
            if arm=='joint':
                g=corrected(g,p['codes'],v['z'])
            fit,_=bridge._fit_native_plane(p,i)
            w=fit.predict(load(S,a,g)[0])[0]
            audit=dict(key=identity,S_rel=difference(v['S'],S),instrument_rel=difference(v['prediction'],w),
                       sigma_max=float(np.linalg.svd(S,compute_uv=False)[0]),
                       reciprocity_rel=difference(S,S.T))
            for k,tv in model.model.last_audit.items():
                if type(tv) in (float,int,np.float64):
                    audit['physics_'+k]=tv
            assert max(audit[k] for k in ('S_rel','instrument_rel','reciprocity_rel'))<1.e-8
            if arm=='v8' and full_run:
                old=next(o for o in prior_results if o['case']==case and o['object_id']==r['object_id'])
                for key in ['rel_l2','inside_rel_l2','bg_rms','h1_noisy_rms','h2_noisy_rms']:
                    audit['archive_'+key+'_abs']=abs(result[key]-float(old[key]))
                # Validate score identity against the nuisance replay without relying on old fit equality.
                if case=='switch_error_16':
                    audit['gamma_check']=abs(result['rel_l2']-forecasts[i]['l2_decomposed'])
                    assert audit['gamma_check']<1e-10
            audits.append(audit)
    assert len(rows)==2*len(jobs())
    A={k:np.asarray(v) for k,v in data.items()}
    for k in ('truth','truth_fine','h1_raw','h2_raw','h1_clean','h2_clean'):
        A[k]=src[k]
    A['target_raw']=p['target_raw']
    A['target_clean']=parent['target_clean']
    A['cell_volume']=vol
    A['holdout_sigma']=SIG
    A['target_sigma']=sig
    bridge.save_npz(OUTPUT/'b_arrays.npz',A)
    write_csv(OUTPUT/'b_objects.csv',rows)
    write_csv(OUTPUT/'b_summary.csv',summary(rows))
    write_csv(OUTPUT/'b_audit.csv',audits)
    write_csv(OUTPUT/'b_forecast_check.csv',forecasts)
    for filename in ('b_predict.csv','b_forecast_sweep.csv','b_forecast_curve.csv','b_fit_manifest.csv','b_seal.json','b_runtime.json'):
        if (OUT/filename).resolve()!=(OUTPUT/filename).resolve():
            shutil.copyfile(OUT/filename,OUTPUT/filename)
    bridge._write_json(OUTPUT/'b_score_cost.json',dict(score_s=wall()-t,score_cpu=cpu()-cpu0,
           unique_endpoints=len(A['x']),total_holdout_s=sum(row['holdout_s'] for row in rows if row['budget']=='wall12' or row['extra'])))
    for s in summary(rows):
        print(s['budget'],s['case'],s['arm'],' '.join(f"{s[k]:.5f}" for k in
            ('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma')),s['rel_l2_wins_vs_v8'],s['cutoffs'])

if __name__=='__main__':
    solve()
