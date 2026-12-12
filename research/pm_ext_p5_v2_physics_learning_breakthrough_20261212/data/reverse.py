"""Run a disjoint inclusive training interval in reverse, on one CPU thread."""
from generate import (HERE, ART, BENCH, COUNTS, FREQUENCIES, Path, clock, cpu, np,
                      argparse, platform, generate, write_json)
import scipy


def run(high,low,out):
    if not 0<=low<=high<COUNTS['train']:
        raise ValueError((low,high))
    start,proc=clock(),cpu()
    with np.load(ART/BENCH.name/'legal/design.npz',allow_pickle=False) as d:
        codes=d['codes']
        assert tuple(d['frequency_ghz'])==tuple(FREQUENCIES[:4]) and codes.shape==(24,12)
    cfg=dict(device='cpu',numpy=np.__version__,scipy=scipy.__version__,
             system=platform.platform(),mode='reverse',completed=[])
    suffix='' if high==199 else f'_{high:04d}'
    for i in range(high,low-1,-1):
        generate('train',i,'cpu',codes,out)
        cfg['completed'].append(i)
        cfg.update(wall_s=clock()-start,cpu_s=cpu()-proc)
        write_json(out/f'audit/run_cpu_tail{suffix}.json',cfg)
    print('TAIL_DONE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('high',type=int)
    p.add_argument('low',type=int)
    p.add_argument('--out',type=Path,default=ART/HERE.parent.name/'data')
    a=p.parse_args()
    run(a.high,a.low,a.out)
