"""Portable sequential entry point for the P6-v2 diagnosis."""
from pathlib import Path
import argparse,sys,subprocess,os,time
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',nargs='?',choices=['all','check','plots'],default='all')
    mode=p.parse_args().action
    jobs={'all':['core','split','tangent','differentiate','factors','spatial','refit','score_refits',
                 'bounds','mesh','figures','audit'],
          'check':['audit'],'plots':['figures']}[mode]
    t=time.perf_counter()
    for job in jobs:
        argv=[sys.executable,'-B',str(HERE/(job+'.py'))]
        if mode=='all' and job=='audit':argv.append('--index')
        subprocess.run(argv,check=True)
        print(job,'finished, cumulative wall time %.2f s'%(time.perf_counter()-t),flush=True)
