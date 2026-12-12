"""Isolated CPU workers for one aligned grid. No credentials or host-specific code."""
import argparse,io,os,tarfile,time,platform,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,scipy
from a_fit import paths,solve,METHOD,TARGETS
from a_metric import PARENT,HERE,WORK,store
ROOT=HERE.parents[1]
def pack(out,grids,oracle):
    if oracle:
        from a_score import verify
        verify()
    def add(file):
        tar.add(file,arcname=file.relative_to(ROOT).as_posix(),recursive=False)
    def subset(file,fields):
        data=io.BytesIO()
        with np.load(file,allow_pickle=False) as z:
            np.savez(data,**{k:z[k] for k in fields})
        inf=tarfile.TarInfo(file.relative_to(ROOT).as_posix());inf.size=data.tell()
        data.seek(0);tar.addfile(inf,data)
    with tarfile.open(out,'w:gz') as tar:
        for f in ('a_prior','a_fit','a_metric','a_worker')+(('a_diagnostics','a_score') if oracle else ()):
            add(HERE/(f+'.py'))
        for f in ('contract','physics','reconstruct','material_polish')+(('score',) if oracle else ()):
            add(PARENT/(f+'.py'))
        add(HERE.parent/'port_maxwell_gpu_fresnel_20261207/refine/kernel3.py')
        for f in ('network','design'):
            add(HERE.parent/'port_maxwell_parasitic_ceiling_break_20261209'/(f+'.py'))
        for n in grids:
            add(WORK/'moments'/f'n{n}.npz')
            d=store(n)
            subset(d/'legal/design.npz',('codes','gamma','background_s','n','frequency_ghz'))
            for t in TARGETS:
                subset(d/'legal'/f'{t}.npz',('ideal_70','ideal_sigma_70','coded_70','coded_sigma_70'))
                for view,m in METHOD.items():
                    subset(d/'predictions'/f'{t}_70_{m}.npz',('x',))
                    if oracle:add(WORK/'a'/f'n{n}_{t}_{view}_state.npz')
                if oracle:subset(d/'vault'/f'{t}.npz',('x_projected','fine_s','coded_clean','tolerance'))
    print('staged',out,out.stat().st_size,flush=True)
def job(item):
    k,n,t,v,device=item
    if v=='oracle':
        from a_diagnostics import counter
        counter(n,t,device)
    else:
        assert not (store(n)/'vault').exists(),'Use a training-only staged directory'
        solve(n,t,v,device,k)
    return n,t,v
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--grids',type=int,nargs='+',choices=(12,16),default=[12])
    ap.add_argument('--oracle',action='store_true')
    ap.add_argument('--pack',type=Path)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--device',choices=('cpu','mps'),default='cpu')
    opt=ap.parse_args()
    if opt.pack:
        pack(opt.pack,opt.grids,opt.oracle)
        return
    start=time.perf_counter()
    print('platform',platform.system(),platform.machine(),sys.version.split()[0],np.__version__,scipy.__version__,
          'workers',opt.workers,'device',opt.device,'grids',opt.grids,'oracle',opt.oracle,flush=True)
    jobs=[(k,n,t,v,opt.device) for k,(n,t,v) in enumerate(paths()) if n in opt.grids]
    if opt.oracle:jobs=[(0,n,t,'oracle',opt.device) for n in opt.grids for t in TARGETS]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for group in pool.map(job,jobs):
            print('completed',group,round(time.perf_counter()-start,3),flush=True)
    print('finished',len(jobs),'seconds',round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':main()
