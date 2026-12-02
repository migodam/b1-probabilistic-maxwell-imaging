"""Interleave charged DIR1 arms within observation, using only sealed-out TRAIN inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from threading import Lock
from time import perf_counter, perf_counter_ns, process_time
import traceback

import numpy as np


ARMS = ('bie_tm', 'soft_cie_dual', 'nie_tm', 'dbim_dual',
        'bie_dual', 'soft_cie_tm', 'nie_dual', 'dbim_tm')
THREAD_LIMITS = {
    'OPENBLAS_NUM_THREADS': '1',
    'VECLIB_MAXIMUM_THREADS': '1',
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'BLIS_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
    'PYTHONUNBUFFERED': '1',
}


def wall_utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def load():
    try:
        return os.getloadavg()
    except OSError:
        return None


def complete(output, arm, budget, method_revision=None):
    trace = output / 'trace.json'
    if not trace.is_file():
        return False
    info = json.loads(trace.read_text())
    if info.get('wall_budget_s') != budget:
        raise ValueError(f'{output} has a different wall budget')
    method, mode = arm.rsplit('_', 1)
    pols = ['TM'] if mode == 'tm' else ['TM', 'TE']
    if info.get('method', method) != method or info.get('polarizations', pols) != pols:
        raise ValueError(f'{output} has a different method or polarization')
    if method_revision is not None and info.get('method_revision') != method_revision:
        raise ValueError(f'{output} has a different method revision')
    if info.get('selected_audit') is not None and not (output / 'selected.npz').is_file():
        raise FileNotFoundError(f'{output} has a selection without its prediction')
    return True


class Matrix:
    def __init__(self, options):
        self.options = options
        self.lock = Lock()
        self.active = set()
        self.ledger = options.ledger
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.block = options.block or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        self.env = dict(os.environ, **THREAD_LIMITS)

    def record(self, kind, **payload):
        entry = dict(kind=kind, block=self.block, recorded_utc=wall_utc(), **payload)
        with self.lock:
            with self.ledger.open('a') as file:
                fcntl.flock(file, fcntl.LOCK_EX)
                file.write(json.dumps(entry, allow_nan=False) + '\n')
                file.flush()
                fcntl.flock(file, fcntl.LOCK_UN)

    def preload(self, alias):
        import bie
        import bie_geometry
        from invert import invert as inverse_bie
        import skimage.measure
        from threadpoolctl import threadpool_info

        _ = skimage.measure.find_contours
        engines = {'bie': inverse_bie}
        if any(not arm.startswith('bie_') for arm in self.options.arms):
            specification = importlib.util.spec_from_file_location('dir1_pixels_engine', self.options.pixel_entry)
            pixel = importlib.util.module_from_spec(specification)
            sys.modules[specification.name] = pixel
            specification.loader.exec_module(pixel)
            engines['pixels'] = pixel.invert
        threadpool_info()
        from_environment = os.environ.get('DIR1_CASE_CLOCK_START_NS')
        started = perf_counter() if from_environment is None else int(from_environment) * 1e-9
        self.record('case_shared_startup', alias=alias, pid=os.getpid(),
                    startup_wall_s=perf_counter() - started, startup_cpu_s=process_time(),
                    imported=list(engines), mac_load=load())

        def reset():
            bie._prepared_geometry.cache_clear()
            bie_geometry._spline_basis.cache_clear()
            bie_geometry.gauss.cache_clear()
            gc.collect()

        return engines, reset

    def run_arm(self, alias, source, arm, ordinal, budget, engines, reset):
        from invert import METHOD_REVISION

        output = self.options.output / alias / arm
        output.parent.mkdir(parents=True, exist_ok=True)
        revision = METHOD_REVISION if arm.startswith('bie_') else None
        if complete(output, arm, budget, revision):
            self.record('arm_already_complete', alias=alias, arm=arm, wall_budget_s=budget)
            return
        if output.exists() and any(output.iterdir()):
            partial = output.parent / f'{arm}.partial.{self.block}'
            output.rename(partial)
            self.record('preserved_incomplete_output', alias=alias, arm=arm, path=str(partial))
        output.mkdir(exist_ok=True)
        method, mode = arm.rsplit('_', 1)
        before_reset = perf_counter()
        reset()
        reset_wall = perf_counter() - before_reset
        self.record('arm_start', alias=alias, arm=arm, order_in_case=ordinal,
                    wall_budget_s=budget, path=str(source), pid=os.getpid(),
                    cache_reset_wall_s=reset_wall,
                    method_revision=revision,
                    peak_rss_before_arm_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    mac_load=load())
        log = output / 'process.log'
        before, error, receipt = perf_counter(), None, {}
        try:
            with log.open('a') as standard, redirect_stdout(standard), redirect_stderr(standard):
                before, cpu = perf_counter(), process_time()
                config = dict(mode=mode, wall_seconds=budget, output_dir=output,
                              wall_started=before, cpu_started=cpu)
                engine = engines['bie'] if method == 'bie' else engines['pixels']
                if method != 'bie':
                    config['method'] = method
                receipt = engine(source, **config)
                print(json.dumps({key: value for key, value in receipt.items() if key != 'events'}))
        except Exception as exception:
            error = exception
            with log.open('a') as standard:
                traceback.print_exc(file=standard)
        finally:
            self.record('arm_end', alias=alias, arm=arm, process_wall_s=perf_counter() - before,
                        exit_code=int(error is not None), solver_cpu_s=receipt.get('cpu_actual_s'),
                        solver_wall_s=receipt.get('wall_actual_s'),
                        selected_audit=receipt.get('selected_audit'), stop=receipt.get('stop'),
                        method_revision=receipt.get('method_revision'),
                        peak_rss_after_arm_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        mac_load=load())
        if error is not None or not receipt:
            raise RuntimeError(f'{alias}/{arm} failed, see {log}') from error

    def run_case(self, source, rotation):
        alias = source.stem
        engines, reset = self.preload(alias)
        with np.load(source, allow_pickle=False) as observation:
            dual = 'train_te' in observation.files
        if self.options.budget is not None:
            budget = self.options.budget
        else:
            budget = 30 if alias.startswith('N') else 45
        arms = ARMS[rotation % len(ARMS):] + ARMS[:rotation % len(ARMS)]
        arms = [arm for arm in arms if arm in self.options.arms and (dual or arm.endswith('_tm'))]
        self.record('case_plan', alias=alias, arms=arms, wall_budget_s=budget, dual=dual)
        failures = []
        for ordinal, arm in enumerate(arms):
            try:
                self.run_arm(alias, source, arm, ordinal, budget, engines, reset)
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(str(error))
                self.record('arm_failure', alias=alias, arm=arm, error=str(error))
        return failures

    def start_case_process(self, source):
        alias = source.stem
        child = self.options.output / alias
        child.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), str(source), '--case-worker',
                   '--block', self.block, '--ledger', str(self.ledger.resolve()),
                   '--output', str(self.options.output.resolve()),
                   '--pixel-entry', str(self.options.pixel_entry.resolve()),
                   '--fresh-ready', str(self.options.fresh_ready.resolve()), '--arms', *self.options.arms]
        if self.options.budget is not None:
            command.extend(('--budget', str(self.options.budget)))
        with self.lock:
            others = sorted(self.active)
            self.active.add(alias)
        self.record('case_process_start', alias=alias, active_other_cases=others, mac_load=load())
        started = perf_counter()
        try:
            environment = dict(self.env, DIR1_CASE_CLOCK_START_NS=str(perf_counter_ns()))
            with (child / 'launcher.log').open('a') as log:
                result = subprocess.run(command, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, check=False)
        finally:
            with self.lock:
                self.active.discard(alias)
        self.record('case_process_end', alias=alias, exit_code=result.returncode,
                    process_wall_s=perf_counter() - started, mac_load=load())
        return [] if result.returncode == 0 else [f'{alias} has failures, see {child / "launcher.log"}']

    def run(self):
        cohort_order = {'H': 0, 'F': 1, 'N': 2}
        sources = sorted(set(path.resolve() for path in self.options.observations),
                         key=lambda p: (cohort_order.get(p.stem[:1], 3), p.stem))
        if len(set(path.stem for path in sources)) != len(sources):
            raise ValueError('observation filenames must define unique case aliases')
        fresh = {path.stem for path in sources if path.stem.startswith('N')}
        if fresh:
            if not self.options.fresh_ready.is_file():
                raise FileNotFoundError('fresh lanes require the root FRESH_READY.json release marker')
            release = json.loads(self.options.fresh_ready.read_text())
            if 'ready_aliases' in release:
                blocked = fresh - set(release['ready_aliases'])
                if blocked:
                    raise ValueError('fresh lanes pending qualification: ' + ', '.join(sorted(blocked)))
        if any(not path.is_file() or path.suffix != '.npz' for path in sources):
            raise FileNotFoundError('every explicit observation path must be a TRAIN NPZ')
        if any(not a.startswith('bie_') for a in self.options.arms) and not self.options.pixel_entry.is_file():
            raise FileNotFoundError(f'pixel entry unavailable: {self.options.pixel_entry}')
        if self.options.case_worker:
            if len(sources) != 1:
                raise ValueError('exactly one TRAIN NPZ is required by a fresh case worker')
            source = sources[0]
            failures = self.run_case(source, sum(source.stem.encode('utf-8')))
            for failure in failures:
                print(failure, file=sys.stderr)
            return int(bool(failures))
        self.record('block_start', aliases=[p.stem for p in sources], arms=self.options.arms,
                    max_active_cases=self.options.workers, core_count=os.cpu_count(),
                    thread_limits=THREAD_LIMITS, mac_load=load())
        failures = []
        with ThreadPoolExecutor(max_workers=self.options.workers) as pool:
            jobs = [pool.submit(self.start_case_process, source) for source in sources]
            for job in as_completed(jobs):
                failures.extend(job.result())
        self.record('block_end', failures=failures, mac_load=load())
        for failure in failures:
            print(failure, file=sys.stderr)
        return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = Path(__file__).resolve().parents[1]
    parser.add_argument('observations', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=task / 'run' / 'online_predictions')
    parser.add_argument('--ledger', type=Path, default=task / 'run' / 'matrix_ledger.jsonl')
    parser.add_argument('--fresh-ready', type=Path, default=task / 'run' / 'FRESH_READY.json')
    parser.add_argument('--pixel-entry', type=Path, default=task / 'src' / 'invert_pixels.py')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--budget', type=float)
    parser.add_argument('--case-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--block', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.budget is not None and args.budget <= 0:
        parser.error('budget must be positive')
    raise SystemExit(Matrix(args).run())


if __name__ == '__main__':
    main()
