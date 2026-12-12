"""Colab continuation of sealed C fields. Build locally, run in a fresh runtime.

    python remote_readout.py pack /path/inputs.zip
    python research/pm_ext_p1_pfsom_20261212/fresnel/remote_readout.py run /path/results.zip
No provider account state, target masks, raw scan or measured test fields in either archive.
"""
from pathlib import Path
import io,os,sys,json,zipfile,subprocess,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TASK=HERE.relative_to(ROOT)
BASE=Path(".artifacts")/HERE.parent.name/HERE.name
PARENT=Path("research/port_maxwell_full_audit_remediation_20261211/d_fresnel_forward.py")
LIB=Path("research/port_maxwell_gpu_fresnel_20261207/refine")
TRAIN=Path(".artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed")
CASES=('target-01','target-03')

def pack(path):
    import numpy as np
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        def add(p):
            z.write(ROOT/p,p)
        for fn in ('remote_readout.py','readout.py','contract.py','streamed.py','dyadic.c',
                   'verify.py','first_step_audit.py','fit.py','t4_readout.py'):
            add(TASK/fn)
        for fn in ('fresnel_dbim.py','cie3d.py','batched_vie.py','kernel3.py'):
            add(LIB/fn)
        # Preserve the complete source of the physical class. Exclude the
        # unrelated published shape diagnostic and its two imports.
        text=(ROOT/PARENT).read_text().split('class CylinderState(')[0]
        text='\n'.join(line for line in text.splitlines()
                       if not line.startswith(('from fresnel_geometry_score ','from fresnel_nominal_audit ')))
        assert 'class AuditedCpuState' in text and 'nominal_fraction' not in text
        z.writestr(str(PARENT),text+'\n')
        for fn in ('calibration.json','fit_observation.txt'):
            add(TRAIN/fn)
        for case in CASES:
            for suffix in ('_fit.npz','_predict_keys.npz'):
                add(TRAIN/(case+suffix))
            for method in ('som','tsom','dbim'):
                p=BASE/'main'/case/method
                add(p/'fit.json')
                buf=io.BytesIO()
                with np.load(ROOT/p/'training.npz',allow_pickle=False) as a:
                    np.savez_compressed(buf,material=a['material'])
                z.writestr(str(p/'training.npz'),buf.getvalue())

def run(path):
    os.chdir(ROOT)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    import numpy as np,scipy,platform
    start=time.perf_counter()
    meta=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              platform=platform.system(),tasks=[],source='sealed material / prediction keys')
    if __import__('shutil').which('nvidia-smi'):
        meta['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
    print(meta,flush=True)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for args in [('verify.py',),('first_step_audit.py',)]+[('readout.py','main',case,'dbim','48') for case in CASES]:
            t=time.perf_counter()
            subprocess.run([sys.executable,'-B',str(TASK/args[0]),*args[1:]],check=True)
            meta['tasks'].append(dict(argv=list(args),wall=time.perf_counter()-t))
        for name in ('first_step_check.json','first_step_sources.csv','operator_check.json'):
            z.write(TASK/'evidence'/name)
        for case in CASES:
            p=BASE/'main'/case/'dbim'
            for name in ('readout48.json','prediction48.npz'):
                z.write(p/name)
        meta['total_seconds']=time.perf_counter()-start
        z.writestr(str(TASK/'evidence/colab_environment.json'),json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    action,path=sys.argv[1:]
    {'pack':pack,'run':run}[action](Path(path).resolve())
