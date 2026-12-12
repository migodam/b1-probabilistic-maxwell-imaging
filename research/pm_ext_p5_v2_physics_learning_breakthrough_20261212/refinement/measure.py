"""One independent call at one SNR. No fitted material or state is accepted as input."""
from solver import *
import argparse
def identity(group,i):
    assert group in ('old','new','stress')
    return TARGETS[i] if group=='old' else f'conf{i:02d}' if group=='new' else f'ood{i:04d}'
def observe(group,i,db):
    key=identity(group,i)
    p=K/'inputs'/group/f'{key}_{db}.npz'
    with np.load(p,allow_pickle=False) as z:
        assert set(z.files)=={'y','sigma'} and z['y'].shape==(4,24,4,4)
        return z['y'],float(z['sigma'])
def regime(arm):
    return 'A' if arm in ('P','L') else arm
def run(group,i,db,arm,backend):
    setup(backend)
    launch=(here/'evidence/decision.json')
    lock=json.loads(launch.read_text())
    assert arm in lock['arms'][group]
    cfg=lock['plan']
    assert asdict(policy())==lock['prefix']
    ident=identity(group,i)
    path=K/'results'/group/f'{ident}_{db}_{arm}.npz'
    if path.exists() and path.with_suffix('.json').exists():
        v=json.loads(path.with_suffix('.json').read_text())
        assert v['lock']==lock and v['machine']['backend']==backend
        print('finished previously',path.stem,flush=True)
        return
    for p in path.parent.glob(f'{ident}_{db}_*.json'):
        assert json.loads(p.read_text())['machine']['backend']==backend
    machine=system(backend)
    wall,core=clock(),cpu()
    y,sigma=observe(group,i,db)
    opened=clock()
    mix=cfg['fraction'] if arm in ('A','RAW','CAL','L') else 0.
    f=load_solver(backend) if arm!='C' else None
    op=create_op(mix,linear=arm=='L')
    w=clock()
    z,p0=initial_pass(y,sigma,regime(arm),f,backend)
    ready=clock()
    feed=z['input']
    eng=Fine(feed,sigma,backend,op)
    built=clock()
    a,record=advance(eng,z['coarse_x'],backend,cfg['trials'],cfg['mode'],points=cfg['points'])
    gross=clock()-wall
    a['input']=feed.copy()
    a['coarse_history']=z['history'].copy()
    for k,v in z.items():
        if k.startswith('coarse_'):a[k]=v
    for key,r in record['endpoints'].items():
        r['charged_s']=float(w-wall+p0['endpoints']['coarse']['online_s']+built-ready+r['raw_s']+r['forecast_s'])
        r['alert']=int(r['fit']>2.5 or r['peak']>=5.49)
    info=dict(group=group,idx=i,target=ident,snr=db,arm=arm,model_mix=mix,mode=cfg['mode'],sigma=sigma,
          machine=machine,gross_s=gross,job_cpu_s=cpu()-core,input_s=opened-wall,weights_s=w-opened,setup_s=built-ready,
          prefix_complete_s=ready-w,prefix=p0,lock=lock,**record)
    write_npz(path,**a);write_json(path.with_suffix('.json'),info)
    print('stored',path.name,'gross',round(gross,3),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('group',choices=['old','new','stress'])
    arg.add_argument('idx',type=int)
    arg.add_argument('snr',type=int,choices=[70,80])
    arg.add_argument('arm',choices=['C','P','A','L','RAW','CAL'])
    arg.add_argument('backend',choices=['cuda','mps','cpu'])
    a=arg.parse_args()
    run(a.group,a.idx,a.snr,a.arm,a.backend)
