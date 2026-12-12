"""Run the unmodified reference optimizer, switching only its VIE factory to the common CUDA implementation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,time,json,zipfile,subprocess
LOC=Path(__file__).resolve().parent
U=LOC.parents[1]
H=U.parent/'port_maxwell_highres_3d_benchmark_20261211'
sys.path[0:0]=[str(H),str(U)]
from contract import TARGETS,write_json
def fit_one(d,line):
    from gpu import CUDAFixture,torch
    import numpy as np,scipy,reconstruct,extend
    import platform
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available()
    made=[]
    class Counted(CUDAFixture):
        def __init__(self,*a,**kw):
            # reconstruct.fixtures omits fine, using Fixture’s default False.
            kw.setdefault("fine",False)
            super().__init__(*a,**kw)
            made.append(self)
        def green(self,u):
            self.ledger['green_apply_calls']+=1
            return super().green(u)
    # Both extend_one and fit call the very same cached factory from reconstruct.py.
    assert reconstruct.fixtures is extend.fixtures
    assert reconstruct.FAST_CAP==40 and reconstruct.POLISH_CAP==65 and extend.EXTRA_TRIALS==65
    reconstruct.Fixture=Counted
    target,sn=line.rsplit('_',1);db=int(sn)
    assert target in TARGETS and db in (70,80)
    stage=d/line
    method='pm_one_stage'
    with np.load(stage/'legal'/(target+'.npz')) as f:
        assert set(f)=={'coded_'+sn,'coded_sigma_'+sn}
    assert not (stage/'predictions').exists()
    started=time.perf_counter()
    reconstruct.fit(stage,target,db,method,hybrid=True,device='cuda')
    assert len(made)==9 and all(isinstance(o,CUDAFixture) for o in made)
    elapsed=[time.perf_counter()-started]
    for i in (1,2):
        extend.extend_one(stage,target,db,method,'cuda',i)
        elapsed.append(time.perf_counter()-started)
    assert len(made)==9
    p=stage/'predictions'/(line+'_'+method+'.npz')
    with np.load(p) as z:
        assert z['x'].shape==(2,12,12,12)
        assert float(z['solve_state_residual_max'])<=1.e-5 and z['prediction_state_residual'].max()<=1.e-5
        info=dict(nfev=z['nfev'].tolist(),charged=z['charged_seconds'].tolist(),
                  stopped=z['stop'].tolist(),status=int(z['solver_status']))
    info.update(target=target,snr=db,elapsed=elapsed,hardware=torch.cuda.get_device_name(),
         device='cuda',torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
         ledgers=[{k:float(v) for k,v in o.ledger.items()} for o in made])
    write_json(stage/'execution.json',info)
def run(d):
    total=0
    for i,name in enumerate(TARGETS):
        for db in ((70,80) if i%2==0 else (80,70)):
            line=f'{name}_{db}'
            p=d/line
            if not (p/'dispatch.json').exists():
                print('starting',line,flush=True)
                clock=time.perf_counter();usage=os.times()
                subprocess.run([sys.executable,'-B','-u',str(LOC/'execute.py'),str(d),line],check=True)
                now=os.times();duration=time.perf_counter()-clock
                write_json(p/'dispatch.json',dict(wall_s=duration,cpu_s=now.children_user+now.children_system-
                                                  usage.children_user-usage.children_system))
                print('closed',line,round(duration,3),flush=True)
            total+=1
            tmp=Path('results.part')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for marker in sorted(d.glob('*/dispatch.json')):
                    for f in sorted(marker.parent.rglob('*')):
                        key=f.relative_to(d)
                        if f.is_file() and 'legal' not in key.parts:
                            assert f.suffix in ('.npz','.json')
                            z.write(f,key.as_posix())
            tmp.replace('results.zip')
    assert total==12
if __name__=='__main__':
    if len(sys.argv)==3:fit_one(Path(sys.argv[1]),sys.argv[2])
    else:run(Path('inputs'))
