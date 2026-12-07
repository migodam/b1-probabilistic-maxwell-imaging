"""Bounded, separate online-job queue with one BLAS/FFT thread per worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
CASES=tuple(f'TEWB{i:02}' for i in range(1,10))
ARMS=('te','te_drop','tm')


def dispatch(task,workers,case,arm,extras,tag):
    env=os.environ | {name:'1' for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}
    log=HERE/'jobs'
    log.mkdir(exist_ok=True)
    t=perf_counter()
    command_prefix=[]
    if task=='invert':
        private_dirs=('reference','scoring','parity','results','offline')
        private_files=('geometry.py','grid_gate.json','fixed_material_audit.json')
        blocks=[f'(deny file-read* (subpath "{HERE/name}"))' for name in private_dirs]
        blocks += [f'(deny file-read* (literal "{HERE/name}"))' for name in private_files]
        blocks += [f'(deny file-read* (literal "{file}"))' for file in (HERE/'__pycache__').glob('geometry*')]
        policy='(version 1)(allow default)' + ''.join(blocks)
        command_prefix=['/usr/bin/sandbox-exec','-p',policy]

    def run(item):
        case,arm=item
        args=[*command_prefix,sys.executable,str(HERE/f'{task}.py'),'--case',case,'--arm',arm,*extras]
        name=f'{task}_{case}_{arm}'
        start=perf_counter()
        with open(log/f'{name}.log','ab') as out:
            result=subprocess.run(args,cwd=HERE,env=env,stdout=out,stderr=subprocess.STDOUT)
        record={'case':case,'arm':arm,'wall_s':perf_counter()-start,'exit':result.returncode}
        print(name,round(record['wall_s'],2),record['exit'],flush=True)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records=list(pool.map(run,product(case,arm)))
    (HERE/f'{task}_{tag}_queue.json').write_text(json.dumps({'wall_s':perf_counter()-t,'records':records},indent=2)+'\n')
    if any(p['exit'] for p in records):
        raise SystemExit(1)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('task',choices=('invert','score','audit_sealed'))
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--tag',default='all')
    a.add_argument('--case',nargs='+',default=CASES)
    a.add_argument('--arm',nargs='+',default=ARMS)
    options,extras=a.parse_known_args()
    dispatch(options.task,options.workers,options.case,options.arm,extras,options.tag)
