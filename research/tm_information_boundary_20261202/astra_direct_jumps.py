"""Replay same target starts, terminal materials and all three offset holdout blocks."""
import argparse
from pathlib import Path
import json
import numpy as np
from experiment_io import ARTIFACT,HERE,load_observation,score_endpoint,write_csv,save_arrays,save_record
from specimens import render
from baseline_methods import run_dbim


def run(extended=False):
    case='tm01__d6p0__a360__n01'
    root=HERE/'relay_results'/'tm01__a360__n01'
    obs=load_observation(ARTIFACT,case)
    side=48
    op=obs.op(side)
    truth=render('tm01',side)
    with np.load(ARTIFACT/'heldout/tm01__d6p0.npz') as z:
        master=z['Y']
        complete=obs.op(side,tx=z['tx_angles'],rx=z['rx_angles'])
    n=len(obs.tx)
    fine=master[:n,:n]
    floor=np.linalg.norm(op.forward(truth.m)-fine)
    rows=[]
    def score(label,m,data,origin,source_meta):
        field=complete.forward(m)
        train=field[:n,:n]
        row=score_endpoint(m,train,truth,obs,fine,floor)
        row.update(case=case,route=label,origin_matches=origin,replay_over_y=np.linalg.norm(train-data)/np.linalg.norm(obs.y),
                   local_CPU=source_meta['cpu_s'],local_updates=source_meta['updates'],local_stop=source_meta['stop'])
        for kind,indices in (('tx',(slice(n,None),slice(None,n))),('rx',(slice(None,n),slice(n,None))),('both',(slice(n,None),slice(n,None)))):
            row[f'held_{kind}']=np.linalg.norm(field[indices]-master[indices])/np.linalg.norm(master[indices])
        rows.append(row)
    for name in ('f0p5','f1','f1p75','f2p5'):
        dest=root/f'{name}_6.npz'
        if not dest.is_file(): continue
        with np.load(root/f'{name}.npz') as previous,np.load(dest) as end:
            origin=np.array_equal(previous['selected_m'],end['start_m']) and not np.any(previous['start_m'])
            m,data=end['selected_m'],end['selected_data']
        score(name+'_6',m,data,origin,json.loads(dest.with_suffix('.json').read_text()))
    target=HERE/'astra_air_extended_d6.npz'
    if extended and not target.is_file():
        results=run_dbim(op,obs.y,start=np.zeros(op.n),max_steps=180,max_cpu=55.,inner_steps=12,radius=obs.noise_radius)
        save_arrays(target,start_m=np.zeros(op.n),selected_m=results.selected_m,selected_data=results.selected_data,raw_m=results.raw_m)
        save_record(target.with_suffix('.json'),dict(cpu_s=results.elapsed_cpu,wall_s=results.elapsed_wall,stop=results.stop,
                    updates=results.updates,history=results.history,max_cpu=55,max_steps=180))
    if target.is_file() and target.with_suffix('.json').is_file():
        with np.load(target) as result:
            score('extended_air_6',result['selected_m'],result['selected_data'],not np.any(result['start_m']),json.loads(target.with_suffix('.json').read_text()))
    write_csv(HERE/'astra_direct_jumps.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extended',action='store_true');run(p.parse_args().extended)
