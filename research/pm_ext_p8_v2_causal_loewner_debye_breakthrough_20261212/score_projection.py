"""Compare posterior projections and precommitted causal estimators without reselection."""
import json
from time import perf_counter,process_time
import numpy as np
from score_b import OUT,RUN,read,write,material,param_row,wave_metrics,upper_triangle,rms,FIELDS,CASES
from b_projection import OUT as PROJECTIONS,CASES_TO_RUN,BASELINES,FAMILIES
FIT={'debye_JTV':'fixed','multi_JTV':'two','cone_JTV':'cone','debye_L2':'fixed'}

def table(label):return read(OUT/(label+'.csv'))
def main():
    t,cpu=perf_counter(),process_time()
    seal=json.loads((PROJECTIONS/'sealed.json').read_text())
    assert seal['complete'] and len(seal['files'])==48
    raw=table('b_scores')+table('cone_scores')
    pars=table('b_parameters')+table('cone_parameters')
    old={(x['case'],x['method']):x for x in raw}
    flat={x['case']:float(x['h2_sigma']) for x in table('b_flat')}
    ref={(x['case'],x['method'],x['model'],x['field']):float(x['rel16']) for x in pars}
    rows=[];wins=[];checks=[]
    for c in CASES:
        with np.load(RUN/'vault'/f'{c}.npz') as h:v=dict(h)
        with np.load(RUN/'legal'/f'{c}.npz') as h:v.update(dict(h))
        for m in BASELINES:
            for model in FAMILIES:
                with np.load(PROJECTIONS/f'{c}_{m}_{model}.npz') as h:z=dict(h)
                keys=dict(case=c,method=m,model=model)
                r=dict(**keys,**material(z['eps'],v))
                for f in ('wall_s','cpu_s','projection_wall_s'):r[f]=float(z[f])
                for a in json.loads(z['audit'].item()):
                    ch=a['audit'];ledger=a['ledger']
                    checks.append(dict(**keys,f=a['frequency'],device=z['device'].item(),
                        residual=ch['max_original_residual'],min_z=ch['main_min_hermitian_z'],max_s=ch['main_spectral_norm_s'],
                        rhs=ledger.get('forward_solve_rhs',0),cpu_fallback_calls=ledger.get('mps_cpu_fallback_calls',0),gmres_rhs=ledger.get('gmres_rhs',0)))
                for p in param_row(c,m,model,z['theta'],v,{}):
                    np.testing.assert_allclose(ref[c,m,model,p['field']],p['rel16'],atol=1.e-10)
                for g in ('h1','h2','h12'):
                    r.update(wave_metrics(g,z[g],v[g+'_70'],v[g+'_clean'],v[g+'_blank'],float(v[g+'_sigma_70'])))
                r['train_sigma']=rms(upper_triangle(z['coded']-v['coded_70']))/(np.sqrt(2.)*float(v['coded_sigma_70']))
                rows.append(r)
        for m,model in FIT.items():
            w=dict(case=c,method=m,model=model)
            for b in (*BASELINES,'both','oracle'):
                q=BASELINES if b in ('both','oracle') else (b,)
                for g in ('h1','h2','h12'):
                    key=g+'_sigma'
                    opp=[float(x[key]) for x in rows if x['case']==c and x['method'] in q and (b=='oracle' or x['model']==model)]
                    if b=='oracle':
                        opp+=[float(old[c,n][key]) for n in q]
                        if g=='h2':opp+=[flat[c]]
                    w[f'{b}_{g}_ratio']=float(old[c,m][key])/min(opp)
                    w[f'{b}_{g}']=int(w[f'{b}_{g}_ratio']<1.)
                w[b+'_double']=w[b+'_h1']*w[b+'_h2']
                w[b+'_all']=w[b+'_double']*w[b+'_h12']
            wins.append(w)
    write('b_post.csv',rows);write('b_post_wins.csv',wins);write('b_post_physics.csv',checks)
    write('b_post_cost.csv',[dict(wall_s=perf_counter()-t,cpu_s=process_time()-cpu)])
    print('Endpoints',len(rows),'new solves',len(checks),'max residual',max(r['residual'] for r in checks))
    for m in FIT:
        print(m,{k:sum(w[k] for w in wins if w['method']==m) for k in ('const_double','ind_double','both_h1','both_h2','both_double','both_all','oracle_double','oracle_all')})
if __name__=='__main__':main()
