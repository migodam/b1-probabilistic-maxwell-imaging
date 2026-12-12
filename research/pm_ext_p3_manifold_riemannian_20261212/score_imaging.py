"""Score only after sealing. Cross-score all endpoints in the same objective."""
from common import *
from seal_imaging import path,stage,records,methods
from mechanism import ALL
from stages import _canonical, _sign_candidates
import score
from reconstruct import regularizer
from acquire import rotate_z
from numpy.linalg import norm
from collections import defaultdict

def mirror(s):
    return np.triu(s)+np.triu(s,1).T
def verify():
    info=json.loads((O/'imaging_seal.json').read_text())
    assert [tuple(r) for r in info['files']]==records()
    assert [tuple(r) for r in info['network_cases']]==ALL
def metric(s,ref):
    a,z,_,_=_canonical(s,ref,c.ACTIVE)
    return dict(error=norm(s-ref)/norm(ref),oracle_error=norm(a-ref)/norm(ref),
                oracle_change=mask(z))
def radius(s,p):
    d,i,j,products=_sign_candidates(16,tuple(c.ACTIVE))
    v=s[i,j]
    score=products@(v.conj()*p[i,j]).real
    dist=np.sqrt(np.maximum(0,4*((1-products)@(abs(v)**2))))
    good=dist>1.e-12
    return np.min(2*(score[0]-score[good])/dist[good])
def network_offline():
    rows=[]
    for t,k in ALL:
        ref=load(H/'vault'/f'{t}.npz')['fine_s'][:4,:16,:16]
        blank,g,w,sigma=inputs(t,k)
        old=original(t,k)
        new=load(O/'network'/f'{t}_{k}.npz')
        meta=json.loads((O/'network'/f'{t}_{k}.json').read_text())
        native=json.loads((H/'stage1'/f'{t}_{k}_passive.json').read_text())['frequencies']
        controls=load(O/'controls'/f'{t}_{k}.npz')
        for i,lam in enumerate(choices(t,k)):
            truth=mirror(ref[i])
            for name in ('cayley','BM','EA','BA','EM'):
                if name in ('cayley','BM'):
                    st=old if name=='cayley' else new
                    s=st['scattering'][i]
                    sec=st['stats'][i,0]
                    nfev=int(st['stats'][i,5])
                    stop=native[i]['stop'] if name=='cayley' else meta[i]['path'][-1]['stop']
                else:
                    s=controls[name][i]
                    nfev,sec=controls[f'{name}_{i}_info'][:2]
                    stop=str(controls[f'{name}_{i}_stop'])
                pred,j=c.coded(s,g[i],derivative=True)
                data_sse=norm(c.take_upper(pred-w[i])/sigma)**2
                ridge=lam*norm(c.packed(s)-c.packed(blank[i]))**2
                row=dict(target=t,snr_db=k,ghz=c.FIT_FREQS[i],method=name,**metric(s,truth),
                         data_sse=data_sse,ridge=ridge,objective=data_sse+ridge,
                         sigma_max=norm(s,2),kappa_load=np.linalg.cond(j),nfev=int(nfev),stop=stop,
                         seconds=sec,rel_new=norm(s-new['scattering'][i])/norm(new['scattering'][i]))
                if name in ('cayley','BM') and i>=2:
                    code='cayley' if name=='cayley' else 'siegel'
                    choice=load(O/'choice'/f'{code}_{t}_{k}.npz')
                    z=choice[f'change_{i}']
                    corrected=apply(s,z)
                    p=mirror(load(O/('pilot' if name=='cayley' else 'pilot_siegel')/f'{t}_{k}.npz')['pred'][i-2])
                    row.update({f'cross_{j}':v for j,v in metric(corrected,truth).items()})
                    row.update(change=mask(z),margin=radius(corrected,p),pilot_distance=norm(p-truth),
                               radius_blank=radius(s,blank[i]),wave_delta=choice[f'wave_err_{i}'].item())
                rows.append(row)
    score.write_csv(E/'network.csv',rows)

def material_offline():
    reg=regularizer(12)
    rows=[];costs=[]
    for t,k in CASES:
        db=load(H/'vault'/f'{t}.npz')
        fine,projected=db['x_fine'],db['x_projected']
        ref=score.material_reference(projected,fine)
        _,g,w,sigma=inputs(t,k)
        stages={a:stage(a,t,k) for a in methods(t,k) if a!='pm'}
        for a in methods(t,k):
            z=load(path(a,t,k))
            extra=0
            if a.endswith('_cross'):
                pilot=load(O/('pilot_siegel' if a.startswith('siegel') else 'pilot')/f'{t}_{k}.npz')
                extra=int(pilot['mvp'])
            for j,budget in enumerate(c.BUDGETS):
                x=z['x'][j]
                row=dict(target=t,snr_db=k,method=a,budget=budget,source='archive' if a in ('pm','cayley') else 'new',
                         **score.material_metrics(x,projected,fine,ref))
                for key in ('h1','h2'):
                    row.update(score.wave_metrics(key,z[key][j],db[f'{key}_{k}'],db[key+'_clean'],
                          db[key+'_blank'],float(db[f'{key}_sigma_{k}'])))
                if t=='hollow_cube':
                    u=(np.arange(24)+.5-12)*1.25/24
                    p=np.stack(np.meshgrid(u,u,u,indexing='ij'),-1)
                    q=rotate_z(p-[-.013,.021,-.017],.17)
                    hollow=np.all(abs(q)<[.245,.240,.263],axis=-1)
                    xx=x.repeat(2,0).repeat(2,1).repeat(2,2)
                    row.update(cavity_mean=xx[hollow].mean(),cavity_fill=(xx[hollow]>=.3).mean())
                for key in ('stop','seconds','cpu_seconds','mvp','batch_mvp','nfev','objective','optimality','final_eval',
                            'train_coded_wave_sigma','prediction_state_residual','prediction_seconds','charged_seconds',
                            'total_mvp','stage1_seconds','stage1_wall_s_allocated_cv','solve_state_residual_max',
                            'fixture_shared_setup_seconds','solve_failed_state_trials'):
                    row[key]=z[key].item() if z[key].ndim==0 else z[key][j].item()
                row.update(pilot_mvp=extra,all_mvp=row['total_mvp']+extra,
                    with_cv_s=row['charged_seconds']+row['stage1_wall_s_allocated_cv'])
                penalty=norm(reg@x.ravel())**2
                raw=0.
                for i,s in enumerate(z['s_fit'][j]):
                    exact=norm(c.take_upper(c.coded(s,g[i])-w[i])/sigma)**2
                    raw+=exact
                    for center,st in stages.items():
                        sm=st['scattering'][i]
                        wave,J=c.coded(sm,g[i],derivative=True)
                        r=c.take_upper(wave-w[i])/sigma
                        y=J@(s-sm)[c.UPPER]/sigma
                        sq=norm(y)**2
                        assert abs(sq-norm(st['whiten'][i]@c.packed(s-sm))**2)<1e-7*max(1.,sq)
                        costs.append(dict(target=t,snr_db=k,method=a,budget=budget,frequency=c.FIT_FREQS[i],
                            center=center,fisher=sq,linear=2*np.vdot(r,y).real,center_sse=norm(r)**2,
                            raw=exact,remainder=exact-norm(r+y)**2,penalty_once=penalty))
                row.update(raw_objective=(raw+penalty)/(2*c.NC))
                rows.append(row)
    score.write_csv(E/'imaging.csv',rows)
    score.write_csv(E/'cross_costs.csv',costs)
    summary=[]
    for k in (70,80):
        for a in ('cayley','cayley_cross','siegel_cross','pm'):
            for b in c.BUDGETS:
                rr=[x for x in rows if x['snr_db']==k and x['method']==a and x['budget']==b]
                if not rr:continue
                vals={key:np.median([r[key] for r in rr]) for key in (
                   'rel_l2','fine_rel_l2','target_interior_rel_l2','target_support_rel_l2','background_rms',
                   'iou_30','volume_ratio','h1_sigma','h2_sigma','h1_clean_sigma','h2_clean_sigma',
                   'train_coded_wave_sigma','seconds','cpu_seconds','prediction_seconds','charged_seconds',
                   'all_mvp','nfev','with_cv_s','raw_objective','stage1_seconds')}
                summary.append(dict(snr_db=k,method=a,budget=b,n=len(rr),**vals))
    score.write_csv(E/'summary.csv',summary)
    for q in summary:
        if q['budget']=='full':
            print(q['snr_db'],q['method'],*[round(q[x],5) for x in ('rel_l2','iou_30','h1_sigma','h2_sigma','charged_seconds')])
if __name__=='__main__':
    verify()
    E.mkdir(exist_ok=True,parents=True)
    material_offline()
    network_offline()
