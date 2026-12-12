"""Run from the root of a private offline bundle using only packaged observations and weights."""
from pathlib import Path
import argparse,subprocess,sys,os,json,time
u=Path(__file__).resolve().parent
root=u.parents[1]
j=root/'.artifacts'/u.name
for key in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
def run(script,*args):
    subprocess.run([sys.executable,'-u',str(u/script),*map(str,args)],cwd=root,check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['ood','panel'])
    p.add_argument('device',choices=['cuda','cpu'])
    p.add_argument('indices')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    indices=[int(v) for v in a.indices.split(',')]
    pressure=a.split=='ood'
    assert pressure or a.device=='cuda'
    assert len(set(indices))==len(indices) and all(i in range(5 if pressure else 6) for i in indices)
    tag='pressure' if pressure else 'panel'
    if not (j/'temp/bps.npz').exists():run('ports.py')
    args=['--split',a.split,'--tag',tag,'--model','final200','--backend',a.device,'--policy',u/'evidence/policy.json']
    for i in indices:
        for sn in ([70] if pressure else [70,80]):
            group=['A'] if pressure else ['C','INIT','A','CAL','RAW']
            k=(i+int(sn==80))%len(group)
            for arm in group[k:]+group[:k]:
                start=time.perf_counter()
                run('experiment.py',*args,'--indices',i,'--db',sn,'--arms',arm)
                print('process_s',i,sn,arm,round(time.perf_counter()-start,5),flush=True)
                temp=a.output.with_suffix('.part')
                run('cloud.py','get',temp,'--split',a.split,'--tag',tag)
                temp.replace(a.output)
    print('finished',a.split,a.device,indices,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main()
