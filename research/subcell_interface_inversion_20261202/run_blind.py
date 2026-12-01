"""Schedule fixed-width same-host blind lanes with immutable audit archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from study_data import RUN, THIS, repeatable_threads
from acquire import dump


def run_observation(path, run, gate, config, parity):
    target = run / 'online_logs' / f'{path.stem}.log'
    target.parent.mkdir(exist_ok=True, parents=True)
    args = [sys.executable, str(THIS / 'blind_inverse.py'), '--input', str(path), '--output', str(run / 'online'),
            '--config', str(config), '--gate', str(gate), '--arm-rotation', str(parity), '--resume']
    started = perf_counter()
    with target.open('a', encoding='utf-8') as log:
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=False)
    wall = perf_counter() - started
    print(f'{path.stem} exit {result.returncode}, block wall {wall:.2f}s', flush=True)
    return dict(alias=path.stem, exit_code=result.returncode, block_wall_s=wall,
                log=str(target.relative_to(run)), arm_rotation=parity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--config', type=Path, default=THIS / 'CONFIG_STAGE1B.json')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run = args.run.resolve()
    gate = run / 'stage1b_release.json'
    if json.loads(gate.read_text()).get('stage1b_authorized') is not True:
        raise SystemExit('The numerical, derivative, and budget entrance tests have not authorized Stage 1B.')
    obs = sorted((run / 'blind').glob('*.npz'))
    if len(obs) != 10:
        raise ValueError('This mechanism study requires all ten frozen polarization observations.')
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_observation, path, run, gate, args.config, i)
                   for i, path in enumerate(obs)]
        results = [reg.result() for reg in as_completed(futures)]
    dump(run / 'stage1b_scheduler.json', dict(workers=args.workers, campaign_wall_s=perf_counter()-started,
                                               thread_environment=repeatable_threads(), results=results))
    if any(result['exit_code'] for result in results):
        raise SystemExit('A study block failed. Inspect the named block log before resuming.')


if __name__ == '__main__':
    main()
