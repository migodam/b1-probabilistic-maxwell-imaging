"""Independent sealed high-electrical-size near-truth gate and contraction replay."""
from pathlib import Path
import numpy as np
from experiment_io import ARTIFACT,HERE,load_observation,angular_indices,score_endpoint,write_csv
from specimens import render


def run():
    rows=[]
    for d in (4,6):
        for s in ('tm01','tm02','tm03','tm04'):
            case=f'{s}__d{d}p0'
            truth=render(s,48)
            full=load_observation(ARTIFACT,f'{case}__a360__n01')
            coarse=full.op().forward(truth.m)
            with np.load(ARTIFACT/'truth'/f'{case}.npz') as t:
                clean=t['Y_clean']
            for a in (360,180,90):
                for n in (1,10,25):
                    oid=f'{case}__a{a}__n{n:02d}'
                    obs=load_observation(ARTIFACT,oid)
                    ix=np.ix_(angular_indices(full.tx,obs.tx),angular_indices(full.rx,obs.rx))
                    floor=np.linalg.norm(coarse[ix]-clean[ix])
                    for level in ('oracle','oracle_micro'):
                        path=HERE/'oracle_results'/oid/(level+'.npz')
                        if not path.is_file():continue
                        with np.load(path) as q:
                            m,data=q['selected_m'],q['selected_data']
                            start=q['start_m']
                        metrics=score_endpoint(m,data,truth,obs,clean[ix],floor)
                        gain=1-np.linalg.norm(m-truth.m.ravel())/np.linalg.norm(start-truth.m.ravel())
                        rows.append(dict(obs_id=oid,level=level,gain=gain,material_pass=metrics['pass_material'],
                                         joint_pass=metrics['pass_joint'],floor_over_noise=floor/obs.noise_radius,
                                         contracted_joint=bool(gain>=.20 and metrics['pass_joint']),
                                         qualified=bool(gain>=.20 and metrics['pass_joint'] and floor<=obs.noise_radius)))
    write_csv(HERE/'astra_high_oracles.csv',rows)
    defaults=lambda items:{label:sum(r[label] for r in items) for label in ('material_pass','joint_pass','contracted_joint','qualified')}
    print({name:defaults([r for r in rows if r['level']==name]) for name in ('oracle','oracle_micro')},
          len(rows),[(r['obs_id'],r['level']) for r in rows if r['qualified']],flush=True)
if __name__=='__main__':
    run()
