"""Launch exactly the registered training run after the development stream completes."""
from pathlib import Path
import sys,os,json,subprocess,time,argparse
U=Path(__file__).resolve().parent
J=Path(os.environ.get('PM2_ROOT',U.parents[1]/'.artifacts'/U.name))
def normal():
    if sys.platform!='darwin':return True
    return int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))==1
def launch(wait):
    lock=json.loads((U/'evidence/lock.json').read_text())
    cfg=lock['training']
    entries=[(f'{kind}/{i:04d}',i+(250612000 if kind=='train' else 250622000))
             for kind in ('train','val') for i in range(cfg[kind])]
    while True:
        missing=next((key for key,_ in entries if not (J/'data'/(key+'.npz')).exists()),None)
        if not missing and normal():break
        if not wait:raise RuntimeError(f'missing {missing} or memory under pressure')
        time.sleep(25)
    for key,seed in entries:
        log=json.loads((J/'data/audit'/(key+'.json')).read_text())
        assert log['seed']==seed and log['item']==key and log['max_residual']<=1e-5
        assert len(log['frequencies'])==(4 if key.startswith('train/') else 5)
    print('Independent samples present',len(entries),time.strftime('%H:%M:%S'),flush=True)
    folder=J/'models'/lock['model']
    receipt=folder/'clock.json'
    assert cfg['seed']==5121202
    if not receipt.is_file():
        argv=[sys.executable,'-u',str(U/'train.py'),'--name',lock['model']]
        for key,v in cfg.items():
            if key!='seed':argv+=['--'+key,str(v)]
        subprocess.run(argv,check=True)
    done=json.loads(receipt.read_text())
    assert all(done[k]==v for k,v in cfg.items())
    assert (folder/'current.pt').is_file()
    while not normal():time.sleep(10)
    subprocess.run([sys.executable,'-u',str(U/'checks.py'),lock['model'],cfg['device']],check=True)
    print('Model and checks ready',time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    launch(p.parse_args().wait)
