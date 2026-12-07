"""Offline full versus TE−L cancellation on sealed reconstructed materials."""
import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from audit import compare
from rig import FREQUENCIES, wave_blocks
from score import mapper
from vie import Electric, integrated_material

HERE=Path(__file__).resolve().parent


def audit(case,arm,grids,budget=180):
    begin=perf_counter()
    out=HERE/'sealed_audit';out.mkdir(exist_ok=True)
    result=out/f'{case}_{arm}_{budget}.npz'
    if result.exists():
        return
    scorefile=HERE/'results'/f'{case}_{arm}_{budget}.npz'
    raw=np.load(scorefile)
    m=raw['coefficients']
    ref_grid=max(int(x.split('_')[0][4:]) for x in raw.files if x.startswith('grid'))
    zb=np.load(HERE/'legal'/'te_reference.npz')['empty']
    arrays={}
    summary={}
    failures={}
    for ind,f in enumerate(FREQUENCIES):
        block=wave_blocks(zb[ind],f)
        reference={name:raw[f'grid{ref_grid}_te_f{f:.2f}_{name}'] for name in block}
        for n in grids:
            full=Electric(n,f,'te')
            drop=Electric(n,f,'te',drop=True)
            material=integrated_material(full,partial(mapper,m),3)
            try:
                z_full,*_=full.total(material,rtol=1e-9)
                z_drop,*_=drop.total(material,rtol=1e-9)
            except RuntimeError as error:
                failures[f'n{n}_f{f:.2f}']=str(error)
                continue
            raw_full=wave_blocks(zb[ind]+z_full,f)
            raw_drop=wave_blocks(zb[ind]+z_drop,f)
            for name in block:
                key=f'n{n}_f{f:.2f}_{name}'
                d_g=raw_full[name]-reference[name]
                d_a=raw_drop[name]-raw_full[name]
                arrays[f'{key}_d_g']=d_g
                arrays[f'{key}_d_a']=d_a
                summary[key]=compare(d_g,d_a)
    total=perf_counter()-begin
    np.savez_compressed(result,**arrays)
    result.with_suffix('.json').write_text(json.dumps({'wall_s':total,
                            'norms':['grid_sigma','ablated_sigma','sum_sigma','cos'],
                            'values':summary,'failed_solvers':failures},indent=2)+'\n')
    print(case,arm,budget,total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs='+',required=True)
    p.add_argument('--arm',nargs='+',default=('te','te_drop','tm'))
    p.add_argument('--grid',nargs='+',type=int,default=(120,180))
    p.add_argument('--budget',type=int,default=180)
    a=p.parse_args()
    for case in a.case:
        for arm in a.arm:
            audit(case,arm,a.grid,a.budget)
