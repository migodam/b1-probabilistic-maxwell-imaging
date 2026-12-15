"""A pair is one constructed witness, not an independent test cohort."""
from pair_core import *
import csv
rows=[]
with open(D/'cross.csv') as fp:
    for r in csv.DictReader(fp):
        j=int(r['pair_id']);obj=f'pbpair_{j:02d}'
        a,n,i=r['receiver'],r['n'],r['row_id']
        obs=f'{obj}/PB3/{a}/M1968_N{n}/2700-3000-3150-3500_K20/secant'
        rows.append(dict(dataset='paper_b_finite_pairs_20261213',object_id=obj,observation_id=obs,
             version=f'{a} M1968 N{n} 干净二点与白化差分',
             path='pairs/data/cross.npz',
             parent_or_note=f"wave[{i}], Z[{i}], u[{j}]，构造来源 {r['source']} {r['dim']} 维。已曝光。"))
assert len(rows)==len(set(x['observation_id'] for x in rows))==110
d.table(D/'observations.csv',rows)

