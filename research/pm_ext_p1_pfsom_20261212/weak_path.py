"""Post-seal audit of the original weak eigenspaces and each paid current-path update."""
import os
for k in ['VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import json,csv
D=Path(__file__).resolve().parent
ART=D.parents[1]/'.artifacts'
BASE=ART/D.name/'cavity'
REF=ART/'port_maxwell_sensitivity_and_nullspace_20261210'/'jacobian_nullspace'
methods=('archive','dbim','passive','pf-a','pf','som','tsom','pf-dbim')

def summary():
    assert len(json.loads((BASE/'seal.json').read_text())['rows'])==84
    rows,trace=[],[]
    for geo in ('closed_modal','near'):
        for i in range(6):
            obj=f'pmpc09_3d_{i+1:02}'
            with np.load(REF/f'{geo}__{obj}__truth__switch.npz') as r:
                truth=r['raw_material_truth'].ravel()
                arch=r['raw_material_estimate'].ravel()
                k,n,_=r['dimension_cutoffs']
                V=r['right_singular_vectors']
                assert V.shape==(216,216) and n==156
                assert np.linalg.norm(V.T@V-np.eye(len(V)))<1e-10
            def metrics(x):
                err=x-truth
                d=err@V
                mismatch=[np.dot(t,t) for t in (d[:k],d[k:n],d[n:])]
                den=truth@truth
                assert abs(sum(mismatch)-err@err)<1e-9
                return dict(rel=np.linalg.norm(err)/np.linalg.norm(truth),
                            strong=mismatch[0]/den,weak=mismatch[1]/den,blind=mismatch[2]/den,
                            weak_share=mismatch[1]/sum(mismatch),weak_square=mismatch[1])
            for label in methods:
                keys=dict(geometry=geo,object=obj,arm=label)
                if label=='archive':
                    rows.append(dict(**keys,**metrics(arch)))
                    continue
                with np.load(BASE/'fits'/f'{geo}__{i:02d}__{label}.npz') as p:
                    meta=json.loads(p['receipt'].item())
                    assert meta['in_budget']
                    rows.append(dict(**keys,**metrics(p['x'].ravel())))
                    if label in ('som','tsom','pf','pf-a'):
                        ok=np.array(meta['elapsed'])<=12.
                        ft=np.asarray(meta['objective'])[ok]
                        j=ft.argmin()
                        assert j==int(p['selected_step'])
                        xx=p['x_trace'][ok]
                        np.testing.assert_array_equal(xx[j],p['x'])
                        for step,x in enumerate(xx):
                            trace.append(dict(**keys,update=step,selected=step==j,
                                            elapsed=meta['elapsed'][step],objective=ft[step],**metrics(x)))
        for label in methods:
            result=[r for r in rows if r['geometry']==geo and r['arm']==label]
            print(geo,label,*[round(float(np.median([r[k] for r in result])),5)
                   for k in ('rel','strong','weak','blind','weak_share','weak_square')],flush=True)
    for name,data in (('weak_endpoints',rows),('weak_trace',trace)):
        with (D/'evidence'/f'{name}.csv').open('w',newline='') as output:
            w=csv.DictWriter(output,fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
if __name__=='__main__':
    summary()
