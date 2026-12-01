"""Recompute selected original-frequency candidates and test a feasible downhill step."""
import csv
import json
from pathlib import Path
import numpy as np

from physics import TMOperator
from specimens import render


def regional(material,truth):
    err=material-truth.m.ravel()
    metrics=dict(relative=np.linalg.norm(err)/np.linalg.norm(truth.m))
    for r in ('strong','weak','cavity','background'):
        w=getattr(truth,r).ravel()
        if w.sum():
            metrics[r]=np.sqrt(np.dot(w,err**2)/w.sum())
    return metrics


def run():
    local=Path(__file__).resolve().parent
    artifact=local.parents[1]/'.artifacts/tm_information_boundary_20261202'
    rows=[]
    cases=['tm02__d1p0__a90__n25','tm01__d4p0__a90__n10','tm01__d6p0__a90__n25',
           'tm02__d6p0__a90__n25','tm03__d6p0__a90__n25','tm04__d6p0__a90__n25']
    for case in cases:
        online=artifact/'online'/f'{case}.npz'
        if not online.is_file():
            continue
        with np.load(online) as z:
            y=z['Y']
            spec=case.split('__')[0]
            ops={}
            noise_radius=float(z['radius'])
            for method in ('bp','som','csi','hard_cie','soft_cie','dbim','oracle'):
                if method!='dbim' and method!='oracle' and case!=cases[0]:
                    continue
                location=local/'baseline_results'/'main'/case if method!='oracle' else local/'oracle_results'/case
                src=location/f'{method}.npz'
                rec=src.with_suffix('.json')
                if not src.is_file() or not rec.is_file():
                    continue
                meta=json.loads(rec.read_text())
                side=int(meta['side'])
                if side not in ops:
                    ops[side]=TMOperator(side,float(z['width']),float(z['k']),z['tx_angles'],z['rx_angles'],
                                         float(z['rx_radius']),float(z['loss']),quadrature=str(z['inverse_quadrature']),receiver_order=4)
                op=ops[side]
                with np.load(src) as saved:
                    m=saved['selected_m']
                    y_archive=saved['selected_data']
                    cpu_cap=meta.get('max_cpu',meta.get('cpu_cap_s'))
                    eligible=saved['candidate_cpu']<=cpu_cap
                    candidates=saved['candidate_data'][eligible]
                    rescored=np.linalg.norm((candidates-y).reshape(len(candidates),-1),axis=1)
                    choice=np.argmin(rescored)
                    min_gap=np.linalg.norm(y_archive-candidates[choice])/np.linalg.norm(y)
                    start_m=saved['start_m'] if 'start_m' in saved else None
                state=op.state(m)
                r=state.data-y
                norm=np.linalg.norm(r)
                record=dict(case=case,method=method,side=side,stop=meta['stop'],
                            selection_abs_gap_over_y=min_gap,
                            replay_abs_gap_over_y=np.linalg.norm(state.data-y_archive)/np.linalg.norm(y),
                            residual_over_noise=norm/noise_radius,
                            **regional(m,render(spec,side)))
                if start_m is not None:
                    record['start_relative']=regional(start_m,render(spec,side))['relative']
                g=op.jtp(state,r)
                descent=-g
                descent[(m<=1e-12)&(descent<0)]=0
                descent[(m>=3-1e-12)&(descent>0)]=0
                jd=op.jvp(state,descent)
                q=np.linalg.norm(jd)**2
                if q>0:
                    t=-np.dot(g,descent)/q
                    for repeat in range(8):
                        trial=np.clip(m+t*descent,0,3)
                        after=np.linalg.norm(op.forward(trial)-y)
                        if after<norm*(1-1.e-10):
                            record.update(feasible_step=t,projected_change_rms=np.linalg.norm(trial-m)/np.sqrt(m.size),
                                          gain_in_SSE=1-(after/norm)**2,
                                          after_material_relative=regional(trial,render(spec,side))['relative'])
                            break
                        t/=2
                rows.append(record)
    if rows:
        with (local/'astra_endpoint_replay.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    run()
