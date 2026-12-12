"""B2. Offline-only scoring after every primary fit and its cutoff prefix close."""
from common import *
from run import ARMS as MAIN,legal,output
ARMS=MAIN+('delay8',)
from scipy.stats import binomtest
from geometry_check import geometry
from concurrent.futures import ProcessPoolExecutor
import argparse

def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))

def pass_check(S,active,g,phase):
    """Exact diagonal hidden-port reference-plane ambiguity for an unrestricted S."""
    idx=passive_indices(len(S),active)
    d=np.ones(len(S),complex)
    d[idx]=np.exp(1j*phase)
    S2=S/d[:,None]/d[None,:]
    return relative(load(S2,active,g*d[idx]**2)[0],load(S,active,g)[0])

def truth_source():
    with np.load(HD/'sealed.npz',allow_pickle=False) as z:
        return {key:z[key] for key in ('h1_clean','h1_raw','h1_empty','h2_clean','h2_raw','h2_empty',
         'z_h1_empty','z_h2_empty','h1_obs_indices','h2_active','h2_gamma','truth','truth_fine')}

def verify_closure():
    seal=json.loads((OUT/'seal.json').read_text())
    assert seal['n']==216 and set(seal['arms'])==set(MAIN)
    seal['extension']=json.loads((OUT/'seal8.json').read_text())
    assert seal['extension']['n']==36
    for token in range(18):
        for F in (1,3):
            for arm in ARMS:
                v=read(output(token,F,arm))
                r=json.loads(v['receipt'].item())
                assert (token,F,arm)==(r['token'],r['nfreq'],r['arm'])
                assert np.isfinite(v['x']).all() and np.isfinite(v['prediction']).all()
    return seal

def summarize(rows):
    groups=[]
    for budget in ('work45','wall'):
        for F in (1,3):
            for scene in SCENES:
                f=[x for x in rows if x['nfreq']==F and x['scene']==scene and x['budget']==budget]
                def subset(arm):
                    return {x['i']:x for x in f if x['arm']==arm and x['available']}
                for arm in ARMS:
                    g=subset(arm)
                    all_rows=[x for x in f if x['arm']==arm]
                    assert len(all_rows)==6
                    r=dict(nfreq=F,scene=scene,arm=arm,budget=budget,n=len(g),
                           cutoffs=sum(x['limit_exceeded'] for x in all_rows),
                           nfev45=sum(x['nfev']==45 for x in all_rows),
                           below_0513=sum(q['rel_l2']<.513 for q in g.values()))
                    if len(g)==0:
                        groups.append(r)
                        continue
                    for key in ('rel_l2','fine_rel_l2','iou','bg_rms','inside_rel_l2','volume_ratio',
                          'fine_bg_rms','fine_inside_rel_l2','fine_volume_ratio','gain','train_noisy_sigma',
                          'train_clean_sigma','h1_noisy_sigma','h2_noisy_sigma','h1_clean_sigma','h2_clean_sigma',
                          'phase_rms_deg','amp_rms_pct','gamma_rel','gamma_raw_rel','tau_rms_deg','seconds','cpu',
                          'orthogonal_retention','tau_min','tau_max','projected_update_norm'):
                        a=[q[key] for q in g.values() if q.get(key)!=None]
                        if a:
                            r[key]=float(np.median(a))
                            if key in ('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma'):
                                r[key+'_q25'],r[key+'_q75']=np.percentile(a,[25,75])
                    for comp in ('v8','nominal','guard'):
                        b=subset(comp)
                        indices=sorted(g.keys() & b.keys())
                        if not indices:continue
                        cond=np.ones(len(indices),bool)
                        for key in ('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma'):
                            vals=np.array([g[i][key]-b[i][key] for i in indices])
                            med=float(np.median(vals));wins=int((vals<0).sum());losses=int((vals>0).sum())
                            if key!='fine_rel_l2':cond&=vals<0
                            if comp=='v8':
                                r[key+'_efficiency']=sum(b[i][key]**2 for i in indices)/sum(g[i][key]**2 for i in indices)
                            r[f'{key}_delta_vs_{comp}']=med
                            r[f'{key}_wins_vs_{comp}']=wins
                            if arm=='adaptive' and comp=='v8':
                                r[key+'_p_sign']=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
                        r[f'all3_vs_{comp}']=int(cond.sum())
                        r[f'gate_vs_{comp}']=len(indices)==6 and r['rel_l2']<.513 and all(
                           r[k]<np.median([q[k] for q in b.values()]) for k in ('rel_l2','h1_noisy_sigma','h2_noisy_sigma'))
                    groups.append(r)
    return groups

def score_part(part):
    tic=wall();cc=cpu()
    if sys.platform=='win32':
        import ctypes
        win=ctypes.windll.kernel32
        win.GetCurrentProcess.restype=ctypes.c_void_p
        win.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
        if not win.SetPriorityClass(win.GetCurrentProcess(),0x4000):raise ctypes.WinError()
    src=truth_source()
    vault=read(OUT/'vault'/'ancillary.npz')
    mapping=json.loads((OUT/'vault'/'mapping.json').read_text())
    config=configuration()
    scoring=bridge._HoldoutScorer(config,src)
    models=[model(f) for f in FREQ]
    surface=read(ED/'fit_packets/switch_error_16.npz')
    ref=read(ED/'fit_packets/paired_16.npz')
    vol=bridge._cell_volume(surface)
    archive=list(csv.DictReader((E/'evidence/e_closed75_phasor_endpoints.csv').open()))
    geo=[];cache={}
    data={k:[] for k in ('key','i','x','h1','h2','S','prediction','gamma','estimated_phase')}
    rows=[];audits=[];unique={}
    print('score start',part,wall()-tic,flush=True)
    for obj in sorted(mapping,key=lambda x:x['token']):
        if not obj['token'] in part:continue
        tok,i,scene=obj['token'],obj['i'],obj['scene']
        for F in (1,3):
            p=legal(tok,F)
            assert np.array_equal(p['target_raw'][0],surface['target_raw'][i])
            assert np.array_equal(p['empty_standard_raw'][0],surface['empty_standard_raw'][i])
            if scene!='shared':
                p0=ref if scene=='exact' else surface
                np.testing.assert_array_equal(p['gamma'][0],p0['gamma_characterized'][i])
            cal=[]
            for k in range(F):
                q={field:p[field][k] for field in ('p_loads_declared','p_empty_anchor','off_board_y','calibration_sigma_real')}
                q['empty_standard_raw']=p['empty_standard_raw'][k:k+1]
                cal.append(bridge._fit_native_plane(q,0)[0])
            diag=geometry(p,models,cal,cache)
            geo.append(dict(**obj,**diag))
            true_g=vault['gamma'][i,:F]
            for arm in ARMS:
                fit=read(output(tok,F,arm))
                log=json.loads(fit['receipt'].item())
                for col in ('orthogonal_retention','tau_min','tau_max'):
                    np.testing.assert_allclose(diag[col],log[col],rtol=2e-7,atol=1e-9)
                base=dict(**obj)
                base.update(log)
                base['observation_id']+=f'__f{F}'
                g=fit['gamma']
                xref=fit['x']
                if scene=='exact' and arm in ('guard','adaptive'):
                    np.testing.assert_array_equal(g,p['gamma'])
                    np.testing.assert_array_equal(xref,read(output(tok,F,'v8'))['x'])
                err=np.log(states(p['codes'],g)/states(p['codes'],true_g))
                base.update(phase_rms_deg=float(np.rad2deg(np.sqrt(np.mean(err.imag**2)))),
                   amp_rms_pct=float(100*np.sqrt(np.mean((np.exp(err.real)-1)**2))),
                   gamma_rel=relative(g,true_g),gamma_raw_rel=relative(p['gamma'],true_g),
                   acquisition_s=24.*F,tau_rms_deg=None)
                tau=np.zeros(8)
                if scene=='shared' and arm in ('guard','adaptive','forced','delay','delay8'):
                    tau=fit['wave_tau' if arm=='delay' else 'tau']
                    base['tau_rms_deg']=float(np.rad2deg(np.sqrt(np.mean((tau-vault['delay_phase'][i])**2))))
                for budget in ('work45','wall'):
                    x=fit['x' if budget=='work45' else 'prefix']
                    if not x.size:
                        rows.append(dict(base,budget=budget,key='',available=False))
                        continue
                    wc=int(not np.array_equal(x,xref))
                    key=f'{tok}:{F}:{arm}:{wc}'
                    if key not in unique:
                        x=x.reshape(6,6,6)
                        start_eval=wall()
                        S=[];pred=[];defect=[]
                        for k in range(F):
                            z,_=models[k].forward(x,audit=True)
                            defect.append(float(models[k].last_audit['relative_state_residual']))
                            sk=z_to_s(z+(p['z_empty_fine'][k]-p['z_empty_coarse'][k]))[0]
                            S.append(sk);pred.append(cal[k].predict(load(sk,p['active'],g[k])[0])[0])
                        S=np.stack(S);pred=np.stack(pred)
                        if not wc:
                            assert relative(S,fit['S'])<1e-10 and relative(pred,fit['prediction'])<1e-10
                        audit=dict(key=key,max_state=max(defect),max_s=float(np.max(np.linalg.svd(S,compute_uv=False))),
                                  gauge_rel=pass_check(S[0],p['active'],g[0],np.linspace(-.15,.17,8)),
                                  S_rel=relative(S,fit['S']) if not wc else None,
                                  input_rel=relative(pred,fit['prediction']) if not wc else None)
                        assert audit['max_state']<1.e-8 and audit['max_s']<=1.+1.e-8 and audit['gauge_rel']<1.e-10
                        tr=src['truth'][i];fine=src['truth_fine'][i]
                        scores=bridge.material_metrics(x,tr,vol)
                        scores.update({'fine_'+k:v for k,v in bridge.material_metrics(np.kron(x,np.ones((2,2,2))),fine,vol/8).items()})
                        scores['gain']=float(np.sum(x*tr)/np.sum(tr**2))
                        sig=np.sqrt(2.)*p['target_sigma_real'][:,None,None,None]
                        scores['train_noisy_sigma']=bridge.rms(upper((pred-p['target_raw'])/sig))
                        scores['train_clean_sigma']=bridge.rms(upper((pred-vault['target_clean'][i,:F])/sig))
                        hp=wall()
                        h1,h2=scoring.predict(x)
                        scores['holdout_s']=wall()-hp
                        scores.update(bridge.holdout_metrics('h1',h1,src,i))
                        scores.update(bridge.holdout_metrics('h2',h2,src,i,triangle=True))
                        for label in ('h1_clean','h1_noisy','h2_clean','h2_noisy'):
                            scores[label+'_sigma']=scores[label+'_rms']/SIGMA_H
                        scores['offline_s']=wall()-start_eval
                        if arm=='v8' and F==1 and scene!='shared' and not wc:
                            old_case='paired_16' if scene=='exact' else 'switch_error_16'
                            old=next(row for row in archive if row['case']==old_case and row['object_id']==obj['object_id'])
                            for k in ('rel_l2','h1_noisy_rms','h2_noisy_rms'):
                                audit['v8_abs_'+k]=abs(scores[k]-float(old[k]))
                        audits.append(audit)
                        unique[key]=scores
                        def padded(a):
                            return np.pad(a,((0,3-len(a)),(0,0),(0,0),(0,0))[:a.ndim])
                        for col,v in dict(key=key,i=i,x=x,h1=h1,h2=h2,S=padded(S),prediction=padded(pred),gamma=padded(g),estimated_phase=tau).items():
                            data[col].append(v)
                    rows.append(dict(base,**unique[key],budget=budget,key=key,available=True))
        print('scored token',tok,len(rows),wall()-tic,flush=True)
    return data,rows,audits,unique,geo,cpu()-cc

def run(workers):
    tic=wall();cc=cpu()
    if sys.platform=='linux':os.nice(10)
    seal=verify_closure()
    # One validation process per part. The online methods have already finished.
    parts=[list(range(j,18,workers)) for j in range(workers)]
    if workers==1:
        records=[score_part(parts[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records=list(pool.map(score_part,parts))
    data={k:[] for k in records[0][0]}
    rows=[];audits=[];unique={};geometries=[];scpu=[]
    for d,r,a,u,g,c in records:
        for k,v in d.items():data[k].extend(v)
        rows.extend(r);audits.extend(a);unique.update(u);geometries.extend(g);scpu.append(c)
    assert len(rows)==504 and len(audits)==len(unique) and len(geometries)==36
    dispatch={}
    for name in ['manifest.csv','manifest8.csv']:
        with (OUT/'fit'/name).open(encoding='utf8',newline='') as stream:
            for item in csv.DictReader(stream):
                k=(int(item['token']),int(item['nfreq']))
                host=item.get('host','single')
                if k in dispatch:assert dispatch[k]==host
                dispatch[k]=host
    assert len(dispatch)==36
    for item in rows+geometries:
        item['host']=dispatch[(item['token'],item['nfreq'])]
    results=OUT/'results'
    results.mkdir(exist_ok=True)
    src=truth_source()
    mapping=json.loads((OUT/'vault'/'mapping.json').read_text())
    vault=read(OUT/'vault'/'ancillary.npz')
    vol=bridge._cell_volume(read(ED/'fit_packets/switch_error_16.npz'))
    all_arrays={k:np.asarray(v) for k,v in data.items()}
    for k in ('truth','truth_fine','h1_raw','h2_raw','h1_clean','h2_clean'):
        all_arrays[k]=src[k]
    all_arrays.update(gamma_true=vault['gamma'],target_clean=vault['target_clean'],
           target_raw=np.stack([legal(next(q['token'] for q in mapping if q['i']==i),3)['target_raw'] for i in range(6)]),
           holdout_sigma=SIGMA_H,target_sigma=np.sqrt(2)*legal(0,3)['target_sigma_real'],cell_volume=vol,
           frequency_ghz=FREQ*3, codes=legal(0,3)['codes'], active=legal(0,3)['active'],
           gamma_declared_by_token=np.stack([legal(j,3)['gamma'] for j in range(18)]),
           true_shared_phase=vault['delay_phase'],true_shared_amp=vault['amplitude'])
    progress=[]
    for r in rows:
        if r['budget']!='work45':continue
        tr=read(output(r['token'],r['nfreq'],r['arm']))['trace']
        assert len(tr)==r['nfev']
        before=tr[:,0]<=r['budget_s']
        assert int(sum(before))==r['prefix_count']
        for k,row in enumerate(tr):
            t,objective,data,accepted=row
            progress.append(dict(key=r['key'],iteration=k+1,elapsed=float(t),objective=float(objective),
                       data_sse=float(data),jac_accepted=int(accepted),within_cutoff=bool(before[k]),
                       best_prefix=bool(r['prefix_time']==t)))
    write_csv(results/'b_progress.csv',progress)
    dump(results/'b_arrays.npz',**all_arrays)
    write_csv(results/'b_objects.csv',rows)
    write_csv(results/'b_summary.csv',summarize(rows))
    write_csv(results/'b_audit.csv',audits)
    write_csv(results/'b_geometry.csv',geometries)
    write_csv(results/'b_observations.csv',mapping)
    write_json(results/'b_cost.json',dict(fit=seal,acquisition=json.loads((OUT/'vault'/'acquisition.json').read_text()),
        score_wall=wall()-tic,score_cpu=cpu()-cc+(sum(scpu) if workers>1 else 0.),score_workers=workers,distinct=len(unique),
        holdout_wall=sum(r['holdout_s'] for r in unique.values())))
    print('finished',len(unique),len(rows),wall()-tic)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3,choices=[1,2,3,4])
    run(ap.parse_args().workers)
