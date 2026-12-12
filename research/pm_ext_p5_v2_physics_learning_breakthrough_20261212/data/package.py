"""Build a geometry-independent, measurement-free generation bundle. Collect finished streams."""
import argparse, io, zipfile, re
from pathlib import Path
import numpy as np
from generate import ART, BENCH, RESEARCH, HERE, stream

def prepare(path):
    base=RESEARCH.parent
    legacy=RESEARCH/'port_maxwell_parasitic_ceiling_break_20261209'
    kernel=RESEARCH/'port_maxwell_gpu_fresnel_20261207'/'refine'/'kernel3.py'
    paths=[kernel, HERE/'strong_mps.py', HERE/'sample_order.py', HERE/'reverse.py', HERE/'generate.py', HERE/'cuda_grid.py', HERE/'package.py',
           BENCH/'physics.py', BENCH/'mps_physics.py', legacy/'network.py']
    config=ART/BENCH.name/'legal'/'design.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p,p.relative_to(base))
        # Remove unrelated simulation examples and IDs from source. Keep original operator functions.
        for p,mark,first,last in (
                (legacy/'design.py','def material(', 'NAMES = ', 'def time_budget('),
                (BENCH/'contract.py','def candidate_codebooks(', 'TARGETS = ', 'SNRS = ')):
            src=p.read_text().split(mark)[0]
            src=src[:src.index(first)] + src[src.index(last):]
            compile(src,str(p),'exec')
            z.writestr(str(p.relative_to(base)),src)
        buffer=io.BytesIO()
        with np.load(config,allow_pickle=False) as d:
            np.savez(buffer,**{k:d[k] for k in ('codes','frequency_ghz','n','n_truth')})
        z.writestr(str(config.relative_to(base)),buffer.getvalue())


def collect(out,path,start=0):
    # write_json and write_npz replace their destination atomically. Ignore partial entries.
    items=list(stream())
    end=start
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for idx,(split,i) in enumerate(items[start:],start):
            sample=out/split/f'{i:04d}.npz'
            record=out/'audit'/split/f'{i:04d}.json'
            if not sample.exists() or not record.exists():
                break
            for p in [sample,record]:
                z.write(p,p.relative_to(out))
            end=idx+1
        for pattern in ('run_cuda_*.json','run_cpu_tail*.json'):
            for p in (out/'audit').glob(pattern):
                z.write(p,p.relative_to(out))
    print('COLLECT',start,end,flush=True)


def unpack(out,path):
    with zipfile.ZipFile(path) as z:
        for key in sorted(z.namelist()):
            if not re.fullmatch(r'(?:audit/(?:train|val|ood)/\d{4}\.json|(?:train|val|ood)/\d{4}\.npz|audit/run_(?:cuda_\d+|cpu_tail(?:_\d+)?)\.json)',key):
                raise ValueError(key)
            dest=out/key
            if dest.exists() and not key.startswith('audit/run_'):
                raise FileExistsError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.part')
            temp.write_bytes(z.read(key))
            temp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','collect','unpack'])
    p.add_argument('path',type=Path)
    p.add_argument('--out',type=Path,default=ART/HERE.parent.name/'data')
    p.add_argument('--start',type=int,default=0)
    a=p.parse_args()
    if a.mode=='prepare':
        prepare(a.path)
    elif a.mode=='collect':
        collect(a.out,a.path,a.start)
    else:
        unpack(a.out,a.path)
