"""Package exact scripts and measurement records, excluding caches and machine-specific helpers."""
import argparse,shutil,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
B='port_maxwell_highres_3d_benchmark_20261211'
C='port_maxwell_highq_parasitic_20261209'
D='port_maxwell_parasitic_ceiling_break_20261209'
A=ROOT/'.artifacts'/HERE.name
ZIP=A/'pm-p7-closed-loop-20261212-replay.zip'
def dependencies():
    sources={B:['physics.py','contract.py','reconstruct.py','acquire.py','score.py','FREEZE_ZH.md'],
        C:['window.py','geometry.py','score_window.py','config_closed_modal_dual.json'],
        D:['acquire.py','design.py','evaluate.py','fit.py','forward.py','inverse.py','network.py',
           'evidence/legal_3d.npz','evidence/sealed_3d.npz'],
        'port_maxwell_gpu_fresnel_20261207':['refine/kernel3.py'],
        'port_maxwell_vector_20261206':['pilot_open_pec.py','pilot_vec_cavity.py','pilot_yee.py']}
    for base,files in sources.items():
        for file in files: yield ROOT/'research'/base/file
    for name in ('contract.json','legal.npz','sealed.npz'):
        yield ROOT/'.artifacts'/C/'closed_modal'/name
    for name in ('legal','vault'):
        yield from (ROOT/'.artifacts'/B/name).glob('*.npz')
def tree(p):
    for file in sorted(p.rglob('*')):
        if (file.is_file() and '__pycache__' not in file.parts and file.name!='.DS_Store'
            and file.suffix not in ('.pyc','.dll','.dylib')):yield file
def members(mode,public=False):
    yield from dependencies()
    for file in tree(HERE):
        if file.name in ('ORIGINAL_REQUEST.md','TASK_RESUME.md'):continue
        if public or file.suffix in ('.py','.cpp','.txt','.sh','.css','.md'):yield file
    if mode=='audit' and not public:
        yield HERE/'evidence/objects.csv'
        yield HERE/'evidence/long.csv'
        yield HERE/'evidence/additional.csv'
    if mode=='render' and not public:
        yield from (HERE/'evidence').glob('*.csv')
        yield from (HERE/'cavity').glob('*.csv')
    for file in tree(A/'cavity'):
        rel=file.relative_to(A/'cavity')
        if 'mpl' in rel.parts or file.suffix not in ('.py','.json','.npz','.log','.csv'):continue
        if mode=='run' and str(rel) not in ('config.json','public.npz','instrument.npz','oracle_only.npz',
               'prediction_geometry.npz','scoring.npz','replay_check.json'):continue
        if 'Traceback' in (file.read_text(errors='replace') if file.suffix=='.log' else ''):continue
        yield file
    if mode!='run':
        for d in ['legal','pred','long']:
            yield from tree(A/d)
        for name in ['pred_seal.json','long_seal.json','extra_seal.json','explore.npz','static_timing.json','oracle_timing.json']:
            yield A/name
    if public:
        for d in ['overload_mac','overload_i9']:yield from tree(A/d)
        for name in ['acquire_optimized.log','feedback.log','i9pilot.log','oracle.log','fit.log','long.log',
                     'policy.log','validation.log','score.log','stats.log','focus/replay.log','latency.log','endpoints.log','extend.log','score_extra.log','recheck_extra.log']:
            if (A/name).exists():yield A/name
def main():
    opts=argparse.ArgumentParser()
    opts.add_argument('--clone',type=Path)
    opts.add_argument('--mode',default='score',choices=['score','run','audit','render'])
    args=opts.parse_args()
    if args.clone:
        dest=args.clone.resolve()
        if dest==ROOT:raise ValueError('Use an empty clone directory')
        for f in members(args.mode):
            target=dest/f.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(f,target)
    else:
        with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for f in members('score',True):z.write(f,f.relative_to(ROOT).as_posix())
        print(ZIP.name,ZIP.stat().st_size)
if __name__=='__main__':main()
