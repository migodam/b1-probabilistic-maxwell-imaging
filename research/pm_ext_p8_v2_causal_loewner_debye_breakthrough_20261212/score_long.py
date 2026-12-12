"""Held-wave and material scores at 182 slots. Never replace the 104-slot panels."""
from score_extra import project
from score_b import (OUT, RUN, FIELDS, METHODS, param_row, material, wave_metrics, rms,
                     costs, upper_triangle, lift, read, write)
from time import perf_counter,process_time
import numpy as np
import json

LONG=RUN/'long'
TARGETS=('d1','d2')
ARMS=(*METHODS,'cone_JTV')
def main():
    start,cpu=perf_counter(),process_time()
    seal=json.loads((LONG/'sealed.json').read_text())
    assert seal['complete'] and set(seal['files'])=={f'predictions/{k}_{m}.npz' for k in TARGETS for m in ARMS}
    prior=read(OUT/'b_scores.csv')+read(OUT/'cone_scores.csv')
    prpar=read(OUT/'b_parameters.csv')+read(OUT/'cone_parameters.csv')
    rows=[];parameters=[];compare=[]
    for case in TARGETS:
        with np.load(RUN/'vault'/f'{case}.npz') as d:v=dict(d)
        with np.load(RUN/'legal'/f'{case}.npz') as d:v.update(dict(d))
        for m in ARMS:
            with np.load(LONG/'predictions'/f'{case}_{m}.npz') as d:z=dict(d)
            eps=z['eps']
            trace=json.loads((LONG/'trace'/f'{case}_{m}.json').read_text())
            assert (trace['cumulative_frequency_slots']==182 and trace['attempted_frequency_slots']==78
                and trace['final_cost']<=trace['initial_cost'])
            a=next(q for q in prior if q['case']==case and q['method']==m)
            r=dict(case=case,method=m,start=trace['initial_cost'],finish=trace['final_cost'],
                   **costs(LONG,case,m),**material(eps,v))
            assert r['max_vie']<3.e-6
            r['train_sigma']=rms(upper_triangle(z['coded']-v['coded_70']))/(np.sqrt(2)*float(v['coded_sigma_70']))
            for g in ('h1','h2','h12'):
                r.update(wave_metrics(g,z[g],v[g+'_70'],v[g+'_clean'],v[g+'_blank'],float(v[g+'_sigma_70'])))
                e=z[g]-v[g+'_70']
                if g=='h2':
                    i,j=np.triu_indices(4);e=e[...,i,j]
                np.testing.assert_allclose(r[g+'_sigma'],np.linalg.norm(e)/np.sqrt(2*e.size)/float(v[g+'_sigma_70']),rtol=1.e-10)
            for key in ('train_sigma','h1_sigma','h2_sigma','h12_sigma','mat16','mat32','iou30'):
                r['base_'+key]=float(a[key])
                r['change_'+key]=r[key]-float(a[key])
            rows.append(r)
            choices=('fixed','two','cone') if m in ('const','ind') else ({'multi_JTV':'two','cone_JTV':'cone'}.get(m,'fixed'),)
            for kind in choices:
                if kind=='cone':theta,re,_=project(eps,True)
                else:theta,re=lift(eps,kind,check=True)
                if 'theta' in z:
                    np.testing.assert_allclose(theta,z['theta'],atol=1.e-7)
                    np.testing.assert_allclose(eps,re,atol=1.e-7)
                    theta=z['theta']
                for q in param_row(case,m,kind,theta,v,{}):
                    p=next(h for h in prpar if h['case']==case and h['method']==m and h['model']==kind and h['field']==q['field'])
                    q.update(base_rel16=float(p['rel16']),change_rel16=q['rel16']-float(p['rel16']))
                    parameters.append(q)
        w={r['method']:r for r in rows if r['case']==case}
        for m in ARMS[2:]:
            kind={'multi_JTV':'two','cone_JTV':'cone'}.get(m,'fixed')
            k={(r['method'],r['field']):r['rel16'] for r in parameters if r['case']==case and r['model']==kind}
            hits={g:int(w[m][g+'_sigma']<min(w[a][g+'_sigma'] for a in ARMS[:2])) for g in ('h1','h2')}
            hits.update({f:int(k[m,f]<min(k[a,f] for a in ARMS[:2])) for f in FIELDS})
            compare.append(dict(case=case,method=m,**hits,double=hits['h1']*hits['h2'],
                three=int(all(hits[f] for f in FIELDS)),joint=int(all(hits.values())),abs30=int(max(k[m,f] for f in FIELDS)<.30)))
    write('long_scores.csv',rows)
    write('long_parameters.csv',parameters)
    write('long_wins.csv',compare)
    write('long_cost.csv',[dict(wall_s=perf_counter()-start,cpu_s=process_time()-cpu)])
    print('Budget sensitivity',len(rows),'cases and methods,',sum(r['attempted_frequency_slots'] for r in rows),'extra slots')
    for r in rows:print(r['case'],r['method'],*(round(r[k],5) for k in ('train_sigma','h1_sigma','h2_sigma','h12_sigma','mat16')))
if __name__=='__main__':main()
