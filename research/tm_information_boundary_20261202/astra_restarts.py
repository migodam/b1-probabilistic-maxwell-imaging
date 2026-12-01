"""Offline diagnostic of one pre-identified blind/oracle gap; all solver starts use only the archived blind map."""
from pathlib import Path
import argparse
import csv
import json
from time import process_time, perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from baseline_methods import run_dbim
from experiment_io import (ARTIFACT, HERE, angular_indices, load_observation,
                           save_arrays, save_record, score_endpoint, write_csv)
from specimens import render


def select_case():
    rows=list(csv.DictReader((HERE/'results/phase_map.csv').open()))
    available=[row for row in rows if float(row['size'])>=4 and row['paired_state']=='initialization_gap']
    if not available:
        return None
    # Prefer high electrical size, followed by narrow aperture and then largest noise.
    return min(available,key=lambda r:(-float(r['size']),int(r['aperture']),-int(r['noise_pct']),r['specimen']))['obs_id']


def run(case):
    out=HERE/'astra_restarts'/case
    wall,cpu=perf_counter(),process_time()
    obs=load_observation(ARTIFACT,case)
    op=obs.op()
    private=ARTIFACT/'truth'/('__'.join(case.split('__')[:2])+'.npz')
    with np.load(private) as a:
        ix,iy=angular_indices(a['tx_angles'],obs.tx),angular_indices(a['rx_angles'],obs.rx)
        fine=a['Y_clean'][np.ix_(ix,iy)]
    truth=render(case.split('__')[0],op.side)
    floor=np.linalg.norm(op.forward(truth.m)-fine)
    rows=[]
    def metrics(label,m,field,start):
        row=score_endpoint(m,field,truth,obs,fine,floor)
        pre=score_endpoint(start,op.forward(start),truth,obs,fine,floor)
        row.update(branch=label,start_l2=pre['relative_l2'],start_radius_ratio=pre['residual_over_noise'],
                   start_joint=pre['pass_joint'])
        return row
    starts={}
    for label,f in [('sealed_blind',HERE/'baseline_results/main'/case/'dbim.npz'),
                    ('sealed_oracle',HERE/'oracle_results'/case/'oracle.npz'),
                    ('sealed_oracle_micro',HERE/'oracle_results'/case/'oracle_micro.npz')]:
        if not f.is_file():
            continue
        with np.load(f) as z:
            m=z['selected_m']
            archive=z['selected_data']
            initial=z['start_m'] if 'start_m' in z else np.zeros(op.n)
        if label=='sealed_blind':
            starts['blind_endpoint']=m
        field=op.forward(m)
        rec=json.loads(f.with_suffix('.json').read_text())
        rows.append(dict(**metrics(label,m,field,initial),stop=rec['stop'],updates=rec['updates'],
                         replay_error_over_observation=np.linalg.norm(field-archive)/np.linalg.norm(obs.y)))
    usable=any(row['pass_joint'] and 1-row['relative_l2']/row['start_l2']>=.20 for row in rows[1:])
    if not usable or rows[0]['pass_joint'] or floor>obs.noise_radius:
        raise ValueError('Selected pair does not satisfy the prespecified oracle/blind/floor gate')
    blind=starts['blind_endpoint']
    rng=np.random.default_rng(2026120217)
    smooth=gaussian_filter(rng.normal(size=(op.side,op.side)),sigma=op.side/10,mode='reflect').ravel()
    smooth-=smooth.mean()
    smooth/=np.sqrt(np.mean(smooth**2))
    # Equal pre-clip RMS, different directions and spatial scales, both GT-free.
    second=gaussian_filter(rng.normal(size=(op.side,op.side)),sigma=op.side/22,mode='reflect').ravel()
    second-=second.mean()
    second-=smooth*(smooth@second)/(smooth@smooth)
    second/=np.sqrt(np.mean(second**2))
    starts.update(coarse_perturb=np.clip(blind+.08*smooth,0,3),short_perturb=np.clip(blind+.08*second,0,3))
    for label,start in starts.items():
        dest=out/f'{label}.npz'
        metadata=out/f'{label}.json'
        if dest.is_file() and metadata.is_file():
            with np.load(dest) as z:
                m=z['selected_m']; data=z['selected_data']
            rec=json.loads(metadata.read_text())
        else:
            result=run_dbim(op,obs.y,start=start,max_steps=64,max_cpu=30.,inner_steps=12,radius=obs.noise_radius)
            m,data=result.selected_m,result.selected_data
            save_arrays(dest,start_m=start,selected_m=m,selected_data=data,raw_m=result.raw_m,raw_data=result.raw_data,
                        candidate_steps=result.candidate_steps,candidate_cpu=result.candidate_cpu)
            rec=dict(history=result.history,stop=result.stop,updates=result.updates,cpu=result.elapsed_cpu,wall=result.elapsed_wall)
            save_record(metadata,rec)
        state=op.state(m)
        residual=state.data-obs.y
        gradient=op.jtp(state,residual)
        projected=-gradient
        projected[(m<1.e-12)&(projected<0)]=0
        projected[(m>3-1.e-12)&(projected>0)]=0
        scale=np.linalg.norm(op.jvp(state,projected))**2
        tau=-np.dot(gradient,projected)/max(scale,1.e-300)
        step=np.clip(m+tau*projected,0,3)
        step_sse=np.linalg.norm(op.forward(step)-obs.y)**2
        rows.append(dict(**metrics(label,m,state.data,start),updates=rec['updates'],stop=rec['stop'],
                         additional_cpu=rec['cpu'],additional_wall=rec['wall'],
                         change_from_blind_rms=np.linalg.norm(start-blind)/np.sqrt(op.n),
                         replay_error_over_observation=np.linalg.norm(state.data-data)/np.linalg.norm(obs.y),
                         exact_projected_step_SSE_gain=1-step_sse/np.linalg.norm(residual)**2))
        write_csv(out/'summary.csv',rows)
    save_record(out/'case.json',dict(case=case,inverse_side=op.side,model_floor_over_noise=floor/obs.noise_radius,
                                     max_steps=64,max_cpu=30,processed_rows=len(rows),
                                     cpu_total=process_time()-cpu,wall_total=perf_counter()-wall))
    print(case,out/'summary.csv',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case')
    opts=parser.parse_args()
    case=opts.case or select_case()
    if case:
        run(case)
    else:
        print('No sealed initialization_gap on 4/6 in the current table')
