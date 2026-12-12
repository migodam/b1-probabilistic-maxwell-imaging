"""Post-seal evaluation of the same geometry sampled at distinct observation pitches."""
from evaluate import ART,sha,save_csv
from compare import read,HERE,FORMAL
from score import wave_metrics,rel_l2,upper_triangle
import json,numpy as np

def evaluate():
    mapping=json.loads((ART/'formal_mapping.json').read_text())['inputs']
    seal=json.loads((ART/'formal'/'sealed.json').read_text())
    root=ART/'formal'/'readout'
    rows=[]; timings=[]
    for n in (24,32):
        baseline={r['ident']:r for r in read(FORMAL/f'scores{n}.csv') if r['method']=='Mesh-Port' and r['budget']=='full'}
        for kind in ('h1','h2'):
            doc=root/(kind+'_'+str(n)+'.json')
            if not doc.exists():continue
            info=json.loads(doc.read_text())
            assert info['script']==sha(HERE/'regrid.py')
            assert len(info['cases'])==len(seal['cases']) and set(info['cases'])==set(seal['cases'])
            assert all(sha(root/p)==h for p,h in info['files'].items())
            for ident in info['cases']:
                name=mapping[ident]['target']
                pred='predictions/full/'+ident+'_Mesh-Port.npz'
                assert sha(ART/'formal'/pred)==seal['files'][pred]
                vault=ART.parent/'acquisition'
                if n==32:vault=vault/'ref32'
                with np.load(ART/'formal'/pred) as b,np.load(root/(ident+'_'+info['tag']+'.npz')) as actual,np.load(vault/'vault'/(name+'.npz')) as v:
                    assert seal['files'][pred]==str(actual['source_sha256'])
                    assert np.array_equal(actual['params'],b['params'])
                    assert str(actual['family'])==str(b['family'])
                    observed,clean,blank=[v[kind+'_'+part] for part in ('70','clean','blank')]
                    sigma=float(v[kind+'_sigma_70'])
                    y=actual[kind]
                    result=wave_metrics(kind,y,observed,clean,blank,sigma)
                    judge=lambda d:d if kind=='h1' else upper_triangle(d)
                    expected=wave_metrics(kind,b[kind],observed,clean,blank,sigma)
                    ref=baseline[ident]
                    delta=float(result[kind+'_contrast_relative'])-float(ref[kind+'_contrast_relative'])
                    assert abs(expected[kind+'_contrast_relative']-float(ref[kind+'_contrast_relative']))<1e-10
                    records=json.loads(str(actual['records']))
                    maxres=max(q['checks'][-1] for q in records)
                    assert maxres<=1e-5
                    row=dict(target=name,ident=ident,grid=n,group=kind,source='Mesh-Port full',
                         parameters_equal=1,reference_change=float(ref[kind+'_contrast_relative']),
                         resampled=result[kind+'_contrast_relative'],difference=delta,
                         original_total=ref[kind+'_relative'],resampled_total=rel_l2(judge(y),judge(observed)),
                         clean_error=result[kind+'_clean_contrast_relative'],noise_multiple=result[kind+'_sigma'],
                         solve_s=sum(q['seconds'] for q in records),residual=maxres,support=int((actual['x']>0).sum()))
                    rows.append(row)
                    for q in records:timings.append(dict(grid=n,group=kind,target=name,ident=ident,**q))
                    print(n,name,kind,'old',round(row['reference_change'],4),'new',round(row['resampled'],4))
    save_csv(HERE/'matched.csv',rows)
    save_csv(HERE/'matched_cost.csv',timings)
if __name__=='__main__':evaluate()
