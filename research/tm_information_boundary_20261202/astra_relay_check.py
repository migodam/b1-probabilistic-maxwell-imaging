"""Verify each buffer inherited by the anchor frequency path and replay 4/6 endpoints."""
from pathlib import Path
import csv
import json
import numpy as np
from experiment_io import ARTIFACT,HERE,load_observation,score_endpoint,angular_indices
from specimens import render


def run():
    rows=[]
    ladder=(.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,4.5,5,5.5,6)
    for context in ('tm01__a360__n01','tm01__a90__n25','tm02__a90__n25','tm03__a90__n25','tm04__a90__n25'):
        parent=None
        for depth,_ in enumerate(ladder,1):
            route=ladder[:depth]
            name='f'+'_'.join(f'{x:g}'.replace('.','p') for x in route)
            base=HERE/'relay_results'/context/name
            if not base.with_suffix('.json').is_file():
                break
            rec=json.loads(base.with_suffix('.json').read_text())
            with np.load(base.with_suffix('.npz')) as z:
                start,m,yhat=z['start_m'],z['selected_m'],z['selected_data']
            record=dict(context=context,destination=route[-1],route_length=depth,
                        linked_exact=np.array_equal(np.zeros_like(start) if parent is None else parent,start),
                        route_ids_match=(tuple(rec['route'])==route),steps=rec['updates'],stop=rec['stop'])
            obs=load_observation(ARTIFACT,rec['obs_id'])
            record['relative_residual']=np.linalg.norm(yhat-obs.y)/np.linalg.norm(obs.y)
            record['log_abs_difference']=abs(record['relative_residual']-rec['selected_rel_res'])
            if route[-1] in (4,6):
                op=obs.op(rec['side'])
                replay=op.forward(m)
                record['replay_rel_error']=np.linalg.norm(replay-yhat)/np.linalg.norm(obs.y)
                truth=render(context[:4],op.side)
                with np.load(ARTIFACT/'truth'/('__'.join(rec['obs_id'].split('__')[:2])+'.npz')) as t:
                    ix,iy=angular_indices(t['tx_angles'],obs.tx),angular_indices(t['rx_angles'],obs.rx)
                    clean=t['Y_clean'][np.ix_(ix,iy)]
                floor=np.linalg.norm(op.forward(truth.m)-clean)
                record.update(score_endpoint(m,replay,truth,obs,clean,floor))
            rows.append(record)
            parent=m
    if rows:
        p=HERE/'astra_relay_audit.csv'
        with p.open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    run()
