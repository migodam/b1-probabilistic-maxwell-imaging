"""Offline-fixed-material parity, grid and cancellation audit."""
from functools import partial
import argparse
import json
from pathlib import Path
from time import perf_counter
import resource

import numpy as np

from geometry import CASES, material, specimens
from rig import FREQUENCIES, SIGMA, rms, wave_blocks
from vie import Electric, integrated_material, integrated_interface_material

HERE=Path(__file__).resolve().parent


def compare(delta_grid,delta_drop):
    norms=[rms(a)/SIGMA for a in (delta_grid,delta_drop,delta_grid+delta_drop)]
    denom=np.linalg.norm(delta_grid)*np.linalg.norm(delta_drop)
    return [*norms,float(np.vdot(delta_grid,delta_drop).real/denom) if denom else 0.]


def main(kind,n,fn,case_ids=CASES,frequencies=FREQUENCIES,mixed=False,full_only=False):
    save=HERE/'parity'
    save.mkdir(exist_ok=True)
    cases=specimens()
    scheme='tm4_' if kind=='tm' else ''
    for f in frequencies:
        full,drop=None,None
        for case in case_ids:
            label=f'{kind}mix' if mixed else kind
            result_path=save/f'{label}_v{n}_fv{fn}_f{f:.2f}_{case}.npz'
            if result_path.exists() and (kind!='te' or full_only or 'z_drop' in np.load(result_path).files):
                continue
            start=perf_counter()
            if full is None:
                full=Electric(n,f,kind)
                drop=Electric(n,f,kind,True) if kind=='te' and not full_only else None
            phi=partial(material,cases[case])
            chi=integrated_interface_material(full,phi,cases[case][6]) if mixed else integrated_material(full,phi,12)
            z_b=np.load(HERE/'reference'/f'{scheme}n{fn}_f{f:.2f}_empty.npz')[kind]
            truth=np.load(HERE/'reference'/f'{scheme}n{fn}_f{f:.2f}_{case}.npz')[kind]
            fw,et,err,iterations=full.total(chi,rtol=1e-9)
            z_full=z_b+fw
            all_waves={
                'reference':wave_blocks(truth,f),'full':wave_blocks(z_full,f),
                'full_native':wave_blocks(full.b_native+fw,f),
            }
            arrays={'z_full':z_full,'z_b':z_b,'z_b_native':full.b_native,'z_ref':truth,'err':err,'iterations':iterations}
            if drop is not None:
                d,e,derr,diterations=drop.total(chi,rtol=1e-9)
                all_waves['drop']=wave_blocks(z_b+d,f)
                arrays.update(z_drop=z_b+d,drop_err=derr,drop_iterations=diterations)
            np.savez_compressed(result_path,**arrays,wall_s=perf_counter()-start,
                                peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                **{f'{stem}_{key}':a for stem,ww in all_waves.items() for key,a in ww.items()})
            tr=all_waves['reference']
            fw=all_waves['full']
            diff=max(rms(a-tr[key])/SIGMA for key,a in fw.items())
            print(kind,n,fn,f,case,round(diff,3),round(perf_counter()-start,2),flush=True)


def summarize(primary_v,secondary_v,refbykind,te_mix=None):
    save=HERE/'parity'
    output={}
    for kind,fn in refbykind.items():
        for case in CASES:
            row={}
            for f in FREQUENCIES:
                label='temix' if te_mix and kind=='te' else kind
                grids=te_mix if label=='temix' else (primary_v,secondary_v)
                files=[save/f'{label}_v{n}_fv{fn}_f{f:.2f}_{case}.npz' for n in grids]
                if not all(path.exists() for path in files):
                    continue
                p,q=map(np.load, files)
                for reference_key in p.files:
                    if not reference_key.startswith('reference_'):
                        continue
                    key=reference_key.removeprefix('reference_')
                    grid=p[f'full_{key}']-p[reference_key]
                    entry={'fine_vie_minus_fvm_sigma':rms(grid)/SIGMA,
                           'native_vie_minus_fvm_sigma':rms(p[f'full_native_{key}']-p[reference_key])/SIGMA,
                           'vie_last_step_sigma':rms(p[f'full_{key}']-q[f'full_{key}'])/SIGMA}
                    if kind=='te' and f'drop_{key}' in p.files:
                        entry['cancellation_grid_drop_sum_cos']=compare(grid,p[f'drop_{key}']-p[f'full_{key}'])
                    row[f'f{f:.2f}_{key}']=entry
            output[f'{case}_{kind}']=row
    (HERE/'fixed_material_audit.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('te','tm','summary'))
    p.add_argument('n',type=int)
    p.add_argument('fvm',type=int)
    p.add_argument('--case',nargs='+',default=CASES)
    p.add_argument('--frequency',nargs='+',type=float,default=FREQUENCIES)
    p.add_argument('--tm-fvm',type=int)
    p.add_argument('--mixed',action='store_true')
    p.add_argument('--full-only',action='store_true')
    p.add_argument('--te-mix',nargs=2,type=int)
    a=p.parse_args()
    if a.kind=='summary':
        summarize(a.n,a.fvm,{'te':320,'tm':a.tm_fvm or 320},a.te_mix)
    else:
        main(a.kind,a.n,a.fvm,a.case,a.frequency,a.mixed,a.full_only)
