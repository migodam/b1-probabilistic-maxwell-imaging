"""Production and development. Only nominal design and legal y/sigma enter this process."""
from trace_input import *
from innovation import correct
from risk import discrepancy,audited_forecast

def reference(x,h,v):
    from importlib.util import spec_from_file_location,module_from_spec
    info=spec_from_file_location('trajectory_corrector',Z7.parent/'trajectory/innovation.py')
    prior=module_from_spec(info)
    info.loader.exec_module(prior)
    return prior.correct(J/'trajectory',x,h,v,False)

def last7(feed,sigma,start,arm,code,maxsteps,adaptive,develop):
    tick=clock()
    eng,st=native_engine(feed,sigma,start)
    x0=st.x.copy()
    t0=clock()
    frozen=np.array(guide('self' if arm=='C' else 'physics','cuda')(x0),dtype=float,copy=True)
    visible_s=clock()-t0
    p={};tt=0.;res={};risk={};directions=None;lev=None
    if arm=='C':
        anchor=net=frozen
        v=x0
    else:
        v,p=pilot(st,eng,frozen)
        if arm!='V':
            lev,res=resolve(st,sigma,S70)
        t=clock()
        net=reference(x0,frozen,v) if arm=='V' else correct(root7,x0,frozen,v,lev,arm=='X')
        weight=code/2.
        assert weight in (.5,1.)
        aim=(1.-weight)*polar(frozen)+weight*(2.*polar(net)-polar(x0))
        anchor=np.clip(invpolar(np.clip(aim,0.,polar(5.5))),0.,5.5)
        tt=clock()-t
        if arm!='V':
            directions,risk=discrepancy(st,sigma,S70,net-v)
    assert anchor.shape==(24**3,) and anchor.min()>=0 and anchor.max()<=5.5
    traces=[];hist=[st.material.copy()];a=b=0
    arr=dict(anchor=anchor,frozen=frozen,proposal=v,learned=net)
    if lev is not None:arr.update(lev=lev,directions=directions)
    end={};extra=0.
    for i in range(1,maxsteps+1):
        st,rec=refine(eng,st,x0,anchor if i==1 else net,True,a,b)
        if rec['accept']:a+=1;b=0
        else:b+=1
        rec['fit_now']=fit(st,sigma)
        traces.append(rec);hist.append(st.material.copy())
        done=i==maxsteps or (adaptive and rec['fit_now']<=2.5)
        if develop or done:
            t=clock()
            if directions is None:pred,info=read_native(st,eng,'cuda')
            else:pred,info=audited_forecast(st,eng,'cuda',directions,sigma)
            tag='u'+str(i) if develop else 'end'
            end[tag]=dict(**info,fit=fit(st,sigma),accepts=a,elapsed_s=t-tick-extra)
            arr.update({tag+'_'+k:v for k,v in pred.items()})
            extra+=clock()-t
        if done:break
    arr['last_history']=np.array(hist)
    return arr,dict(prior_s=visible_s+tt,visible_s=visible_s,corrector_s=tt,pilot=p,resolution=res,risk=risk,
         elapsed_s=clock()-tick,steps=traces,endpoints=end,physics_s=eng.physics,rhs=eng.rhs,audits=eng.audit)

def title7(group,i):
    if group=='old':return TARGETS[i]
    return {'dev':'val%02d','stress':'ood%04d','moment':'moment%02d'}[group]%i

@torch.inference_mode()
def run(group,i,db,arm):
    fixed_device()
    develop=group=='dev'
    if develop:
        assert arm=='A' and 0<=i<15
        codes=(1,2);count=3;ad=False
    else:
        lock=json.loads((Z7/'evidence/lock.json').read_text())
        assert arm in lock['arms'][group]
        codes=(lock['code'],);count=lock['step'];ad=lock['adaptive']
    block_count=3 if arm=='V' else 2
    if arm=='V':codes=(1,);count=2;ad=False
    target=title7(group,i)
    name=target if develop else target+'_'+str(db)
    out=root7/('dev' if develop else 'results/'+group)
    machine=system('cuda')
    torch.cuda.synchronize()
    t=clock();pc=cpu()
    with np.load(root7/'inputs'/group/(name+'.npz'),allow_pickle=False) as d:
        assert set(d.files)=={'y','sigma'}
        y,sigma=d['y'],float(d['sigma'])
        assert y.shape==(4,24,4,4)
    inp=clock()-t
    feed,x,hist,co=coarse(y,sigma,arm)
    t1=clock()
    op=create_op(1. if arm!='C' else 0.)
    eng=Open(feed,sigma,24,op)
    setup_s=clock()-t1
    for n,st,hb,bl in blocks(eng,x,block_count):pass
    assert n==block_count and np.max(np.abs(mean12(st.material)-hb[-1].reshape((12,)*3)))<1.e-10
    for code in codes:
        t2=clock()
        a=arm
        arr,detail=last7(feed,sigma,st,a,code,count,ad,develop)
        arr.update(input=feed,coarse_history=hist,block_history=hb,base_material=st.material)
        torch.cuda.synchronize()
        wall=clock()-t
        task=f'val{i:02d}_b{code}' if develop else f'{group}{i:02d}_{db}_{arm}'
        log=dict(idx=i,target=target,snr=db,group=group,arm=a,sigma=sigma,machine=machine,task=task,coarse=co,
                measurement_s=inp,block_setup_s=setup_s,block=bl,native=detail,b=n,t=len(detail['steps']),
                code=code,adaptive=ad,charged_s=wall,native_s=clock()-t2,cpu_s=cpu()-pc,fit_start=fit(st,sigma))
        write_npz(out/(task+'.npz'),**arr)
        log['saved_s']=clock()-t
        write_json(out/(task+'.json'),log)
        print('predicted',task,round(wall,4),max(co['checks']),max(bl['checks']),flush=True)
    if develop:print('closed dev',i,round(clock()-t,5),flush=True)

if __name__=='__main__':
    g,i,db,arm=sys.argv[1:];run(g,int(i),int(db),arm)
