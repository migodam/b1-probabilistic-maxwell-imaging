"""The frozen 7 coarse states. Development cache is never read by prospective runs."""
from pathlib import Path
import sys,subprocess,time,os
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from inversion import *
from dataclasses import replace
K=J/'refinement'
def policy():
    return replace(Policy(**json.loads((E/'policy.json').read_text())),fine=0)
def validation(idx):
    with np.load(J/'data/val'/f'{idx:04d}.npz') as s:return s['y'],float(s['sigma'])
def load_solver(device):
    return load_net(J/'models/final200/current.pt',device)
def initial_pass(vals,sigma,key,net,device):
    return solve(vals,sigma,key,net,device,policy())
def paced(t0,c0,fraction):
    while True:
        if (K/'control/cancel').exists():raise SystemExit(1)
        if sys.platform=='darwin' and int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))!=1:
            time.sleep(10);continue
        delay=(cpu()-c0)/fraction-(clock()-t0)
        # Allow 25 ms slack. Repeated macOS pressure queries cost CPU while the loop waits.
        if delay<.025:return
        time.sleep(min(6,delay))
def dev(ids,device='mps'):
    m=load_solver(device)
    out=K/'dev/prefix'
    out.mkdir(parents=True,exist_ok=True)
    t,c=clock(),cpu()
    for i in ids:
        dest=out/f'{i:04d}.npz'
        if dest.is_file() and dest.with_suffix('.json').is_file():continue
        paced(t,c,.30 if device=='mps' else 1.)
        y,sig=validation(i)
        d,r=initial_pass(y,sig,'A',m,device)
        assert d['history'].shape==(8,1728)
        write_npz(dest,**d)
        write_json(dest.with_suffix('.json'),r)
        print('coarse saved',i,round(r['job_s'],2),round(cpu()-c,2),flush=True)
if __name__=='__main__':dev([int(i) for i in sys.argv[2:]],sys.argv[1])
