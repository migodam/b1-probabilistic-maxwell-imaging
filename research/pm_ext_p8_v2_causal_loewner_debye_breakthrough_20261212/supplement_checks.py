"""Numerical checks from the saved physical arrays, independent of the summary tables."""
import json
from math import erfc,sqrt
from collections import Counter
import numpy as np
from score_b import CASES,METHODS,FIELDS,OUT,RUN,read
from b_model import FREQ,contract

def table(name):return read(OUT/(name+'.csv'))
def close(x,y):np.testing.assert_allclose(float(x),float(y),rtol=2.e-9,atol=1.e-10)
def metrics(g,p,v):
    e=p-v[g+'_70']
    if g=='h2':
        i,j=np.triu_indices(4)
        e=e[...,i,j]
    return np.linalg.norm(e)/np.sqrt(2.*e.size)/float(v[g+'_sigma_70'])

def pairs():
    folder=RUN/'checks'/'paired'
    theta=table('pair_fields')
    for q in theta:
        close(float(q['difference'])/(float(q['norm_plus'])+float(q['norm_minus'])),q['radius'])
        if q['field']!='eps_inf':assert float(q['radius'])>.30
    distances={(r['pattern'],r['block']):r for r in table('pair_distances')}
    with np.load(RUN/'vault'/'d4.npz') as h:v=dict(h)
    with np.load(RUN/'legal'/'d4.npz') as h:v.update(dict(h))
    for pattern in ('uniform','one_voxel','two_voxel'):
        results=Counter()
        for i,f in enumerate(FREQ):
            views=('coded','h1') if i<6 else ('h2','h12')
            gamma=v['real_gamma'][i]
            waves=[]
            for side in ('plus','minus'):
                with np.load(folder/f'{pattern}_{side}_{i}.npz') as z:
                    a=json.loads(z['audit'].item())
                    assert a['n']==32 and abs(a['frequency']-f)<1.e-9 and a['max_original_residual']<=3.e-6
                    s=z['s']
                    w=contract.coded(s[:16,:16],gamma)
                    p=contract.held_probe_response(s,gamma)
                    waves.append((w[:,np.triu_indices(4)[0],np.triu_indices(4)[1]],p))
            for j,g in enumerate(views):
                q=(waves[0][j]-waves[1][j])/float(v[g+'_sigma_70'])
                results[g]+=float(np.sum(q.real**2+q.imag**2))
        results['all']=sum(results.values())
        for g,d2 in results.items():
            close(d2,distances[pattern,g]['d2'])
            close(erfc(sqrt(d2/8))/2,distances[pattern,g]['binary_error'])
    return len(distances)

def check_extra():
    post=table('b_post');extended=table('long_scores')
    assert len(post)==48 and len(extended)==12
    assert len(table('b_post_physics'))==336 and sum(int(x['attempted_frequency_slots']) for x in extended)==936
    for case in CASES:
        with np.load(RUN/'vault'/f'{case}.npz') as h:v=dict(h)
        for r in [q for q in post+extended if q['case']==case]:
            if 'model' in r:root=RUN/'projection';tail='_'+r['model']
            else:root=RUN/'long'/'predictions';tail=''
            with np.load(root/f"{case}_{r['method']}{tail}.npz") as z:
                for g in ('h1','h2','h12'):close(metrics(g,z[g],v),r[g+'_sigma'])
    assert len(table('b_span'))==144 and len(table('b_relaxation'))==8
    span=table('b_span')
    for r in span:
        if r.get('measured_rel16'):
            close(float(r['best_rel16'])**2+float(r['rescalable'])**2,float(r['measured_rel16'])**2)
    return dict(extended=len(extended),spectral_projections=len(post),distance_checks=pairs(),spatial_columns_checked=len(span))
if __name__=='__main__':print(check_extra())
