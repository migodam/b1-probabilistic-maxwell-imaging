"""Fit-only benchmark runner. Validation and synthetic stress use independent input files."""
from inversion import *
import argparse
import platform
def block_name(name,snr,arm):
    return f'{name}_{snr}_{arm}'
def data(split,k,db=None):
    if split=='panel':
        name=TARGETS[k]
        assert db in (70,80)
        with np.load(SRC/'legal'/f'{name}.npz',allow_pickle=False) as f:
            return name,db,f[f'coded_{db}'],float(f[f'coded_sigma_{db}'])
    assert split in ('val','ood')
    with np.load(J/'data'/split/f'{k:04d}.npz') as f:
        return '%s%04d'%(split,k),int(f['snr']),f['y'],float(f['sigma'])
def policy(fname):
    if fname:
        obj=json.loads(Path(fname).read_text())
        return Policy(**obj)
    return Policy()
def main(a):
    out=J/a.split if a.split=='panel' else J/a.split/a.tag
    out.mkdir(parents=True,exist_ok=True)
    cfg=policy(a.policy)
    device=a.backend
    if device=='cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    if device=='mps':assert torch.backends.mps.is_available()
    if a.split=='panel':
        assert (E/'lock.json').is_file()
        lock=json.loads((E/'lock.json').read_text())
        assert lock['policy']==asdict(cfg) and a.model==lock['model'] and a.backend in lock['backend']
    t=clock()
    net=load_net(J/'models'/a.model/'current.pt',device) if a.arms!='C' else None
    info=dict(platform=platform.platform(),device=device,torch=str(torch.__version__),numpy=np.__version__,
        hardware=torch.cuda.get_device_name() if device=='cuda' else platform.processor(),
        weight_load_s=clock()-t,model=a.model)
    print(json.dumps(info),flush=True)
    start=clock()
    arms=a.arms.split(',')
    for k in map(int,a.indices.split(',')):
        for db in map(int,a.db.split(',')) if a.split=='panel' else [None]:
            order=arms[(k+int(db==80))%len(arms):]+arms[:(k+int(db==80))%len(arms)]
            for arm in order:
                assert arm in ('A','C','INIT','CAL','RAW')
                r=clock()
                name,snr,y,sigma=data(a.split,k,db)
                p=out/(block_name(name,snr,arm)+'.npz')
                load_s=clock()-r
                if a.split=='panel':
                    for other in out.glob(f'{name}_{snr}_*.json'):
                        assert json.loads(other.read_text())['backend']==device
                    if arm!='C':
                        fit=json.loads((J/'models'/a.model/'clock.json').read_text())
                        assert all(fit[k]==v for k,v in lock['training'].items())
                if p.exists() and p.with_suffix('.json').exists():
                    orig=json.loads(p.with_suffix('.json').read_text())
                    assert orig['policy']==asdict(cfg) and orig['machine']['model']==a.model and orig['backend']==device
                    continue
                if a.pause and Path(a.pause).exists():return
                load=os.getloadavg()[0]
                print('begin',p.stem,round(load,2),flush=True)
                arr,rec=solve(y,sigma,arm,net,device,cfg,detail=a.detail)
                rec.update(name=name,snr=snr,machine=info,reading_s=load_s,load_at_start=load,load_at_end=os.getloadavg()[0])
                for point in rec['endpoints'].values():
                    point['sequence_s']=point['charged_s']
                    point['reading_s']=load_s
                    point['load_weights_s']=info['weight_load_s'] if arm!='C' else 0.
                    point['charged_s']+=point['reading_s']+point['load_weights_s']
                write_npz(p,**arr)
                write_json(p.with_suffix('.json'),rec)
                print('saved',p.stem,round(rec['job_s'],3),'run',round(clock()-start,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--split',choices=['val','panel','ood'],required=True)
    a.add_argument('--tag',default='dev1')
    a.add_argument('--model',default='pilot20')
    a.add_argument('--policy')
    a.add_argument('--backend',default='mps',choices=['mps','cuda','cpu'])
    a.add_argument('--indices',default='0,1,2,3,4')
    a.add_argument('--db',default='70,80')
    a.add_argument('--arms',default='A,C,INIT')
    a.add_argument('--pause')
    a.add_argument('--detail',action='store_true')
    main(a.parse_args())
