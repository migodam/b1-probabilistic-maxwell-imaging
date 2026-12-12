"""Single-object online solve. Caller supplies only nominal geometry, frozen weights and that object's fit-band data."""
from anchor import *

class Retained(Fine):
    # Keep the accepted set of 16 open-port fields, even if the last attempt was rejected.
    retained=None
    def state(self,x):
        s=super().state(x)
        p=self.retained
        if p is None or float(s.r@s.r)<(1.-1.e-11)*float(p.r@p.r):
            self.retained=s
        return s

def name(g,i):
    return TARGETS[i] if g=='old' else {'shift':'shift%02d','offset':'offset%02d','new':'conf%02d','stress':'ood%04d'}[g]%i

def run(group,i,db,arm,backend):
    setup(backend)
    task=f'{group}{i:02d}_{db}_{arm}'
    lock=json.loads((here5/'evidence/lock.json').read_text())
    assert arm in lock['arms'][group] and asdict(policy())==lock['coarse']
    chosen=lock['selection']
    target=name(group,i)
    out=store5/'results'/group/task
    machine=system(backend)
    wall,core=clock(),cpu()
    with np.load(store5/'inputs'/group/f'{target}_{db}.npz',allow_pickle=False) as d:
        assert set(d.files)=={'y','sigma'}
        y,sigma=d['y'],float(d['sigma'])
        assert y.shape==(4,24,4,4)
    opened=clock()
    net=load_solver(backend) if arm!='C' else None
    op=create_op(1. if arm!='C' else 0.)
    weighted=clock()
    z,p=initial_pass(y,sigma,arm,net,backend)
    ready=clock()
    feed=z['input']
    eng=Retained(feed,sigma,backend,op)
    built=clock()
    base,base_log=advance(eng,z['coarse_x'],backend,chosen['block'],'scaled')
    tag='n'+str(chosen['block'])
    old=eng.retained
    assert np.array_equal(old.material,base[tag+'_material']) and np.array_equal(old.x,base[tag+'_x'].ravel())
    b=base_log['endpoints'][tag]
    common=weighted-wall+p['endpoints']['coarse']['online_s']+built-ready+b['raw_s']
    arr={'input':feed,'coarse_history':z['history'],'block_history':base['fine_history']}
    fields=['x','material','fit','h1','h2']
    for f in fields:
        arr['base_'+f]=base[tag+'_'+f]
        arr['coarse_'+f]=z['coarse_'+f]
    log=dict(group=group,idx=i,target=target,snr=db,arm=arm,task=task,sigma=sigma,lock=lock,
             backend=backend,machine=machine,measurement_s=opened-wall,weights_s=weighted-opened,base_setup_s=built-ready,
             common_s=common,coarse=p,block=base_log,branches={})
    # No branch sees scores, physical fields, residuals, or forecasts from any sibling branch.
    # The primary is always first for both A and CAL. Each branch pays the full prefix.
    methods=[('U','self' if arm=='C' else 'physics')]
    if arm=='A' and group!='stress':methods+=list(lock['diagnostics'].items())
    for label,kind in methods:
        tick=clock()
        fn=guide(kind,backend)
        child=Fine(feed,sigma,backend,identity_volume)
        child.cache=list(old.records)
        ts=clock()-tick
        steps=chosen['step']
        pred,extra=anchor_steps(child,old,backend,fn,chosen['strength'],steps)
        marker='u'+str(steps)
        for f in fields:arr[label+'_'+f]=pred[marker+'_'+f]
        arr[label+'_anchor']=pred['anchor']
        arr[label+'_history']=pred['native_history']
        e=extra['endpoints'][marker]
        extra.update(prior=kind,setup_s=ts,charged_s=common+ts+e['native_s']+e['forecast_s'],green_rhs=child.rhs)
        log['branches'][label]=extra
        if label=='U':log['full_primary_s']=clock()-wall
        del child,pred,fn
    log['raw_anchors']={}
    if arm=='A' and group!='stress':
        for key in ('U','G'):
            t=clock()
            diagnostic=Fine(feed,sigma,backend,identity_volume)
            diagnostic.cache=list(old.records)
            hs=state24(diagnostic,arr[key+'_anchor'])
            phys=clock()-t
            out_h,detail=read_native(hs,diagnostic,backend)
            for f in ('fit','h1','h2'):arr[key+'_raw_'+f]=out_h[f]
            log['raw_anchors'][key]=dict(**detail,fit_sigma=fit(hs,eng.sigma),elapsed=clock()-t,physics_s=phys,
                                      green_rhs=diagnostic.rhs,audit=diagnostic.audit[-1])
            del diagnostic,hs
    log.update(total_s=clock()-wall,cpu_s=cpu()-core)
    write_npz(out.with_suffix('.npz'),**arr)
    write_json(out.with_suffix('.json'),log)
    print('predicted',task,round(log['full_primary_s'],4),round(log['total_s'],4),flush=True)
if __name__=='__main__':
    g,i,s,arm,backend=sys.argv[1:]
    run(g,int(i),int(s),arm,backend)
