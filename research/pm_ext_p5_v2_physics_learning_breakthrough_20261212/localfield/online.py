"""Inference and legal development driver. No score function or vault path."""
from active import *
def polar(x):return x/(1.+x/3.)
def invpolar(a):return a/(1.-a/3.)
def refine(eng,st,x0,h,local,nok,nfail):
    t=clock()
    if st.jac is None:st.jac=compressed(st,eng,'cuda')
    G,r,check=st.jac
    linear=clock()-t
    c=(1.,.25,.0625)[min(nok,2)]*4.**nfail
    beta=18.*(eng.sigma/S70)**2
    w=beta/np.minimum(2.,np.sqrt(.15**2+x0**2))
    x=st.x
    radius=1./2**nfail
    f=polar if local else (lambda x:x)
    u=f(x);center=(f(h)+c*u)/(1.+c)
    lo=f(np.maximum(0.,x-radius));hi=f(np.minimum(5.5,x+radius))
    scale=(1.+x/3.)**2 if local else np.ones_like(x)
    tG=G*tensor(scale)[None,:] if local else G
    delta,diag=dual_box(tG,r,tensor(u),tensor(center),tensor(w*(1.+c)),tensor(lo),tensor(hi))
    z=np.clip(u+delta,lo,hi)
    y=np.clip(invpolar(z) if local else z,0.,5.5)
    d=tG@tensor(delta);r0=float(st.r@st.r)
    pred=float(r0+2.*float(d@r)+float(d@d))
    rec=dict(**check,**diag,chart='p' if local else 'chi',linear_s=linear,before=r0,predicted=pred,
             factor=c,radius=radius,lambda0=beta,max_chi_step=float(np.abs(y-x).max()),
             step_norm=float(np.linalg.norm(y-x)),jac_scale=float(np.max(scale)),repair_selected=False)
    assert rec['max_chi_step']<=radius+1.e-10
    best=state24(eng,y);val=float(best.r@best.r)
    rec.update(audit=eng.audit[-1],provisional=val,nonlinear_remainder=val-pred)
    if val>=(1.-1.e-11)*r0:
        tp=clock()
        G2,f2,ac=compressed(best,eng,'cuda')
        yt=tensor(y)
        dz,dk=dual(G2,f2,yt,yt,tensor(w),.5)
        repaired=state24(eng,np.clip(y+dz,0.,5.5))
        value=float(repaired.r@repaired.r)
        rec.update(corrected=value,repair=dk,repair_qr=ac,repair_audit=eng.audit[-1],
             repair_s=clock()-tp,repair_selected=bool(value<val))
        if value<val:best=repaired;val=value
    ok=val<(1.-1.e-11)*r0
    rec.update(accept=bool(ok),after=val,pde=best.pde,solve_s=clock()-t)
    return (best if ok else st),rec

def last(feed,sigma,start,arm,steps,develop):
    tick=clock()
    local=arm!='X'
    fn=guide('self' if arm=='C' else 'physics','cuda')
    eng=Open(feed,sigma,24,identity_volume);eng.checked=False
    eng.cache=list(start.records)
    st=regrid(start,eng);x0=st.x.copy()
    hts=clock();h=np.array(fn(x0.copy()),dtype=float,copy=True)
    assert h.shape==(24**3,) and h.min()>=0 and h.max()<=5.5
    prior_s=clock()-hts
    traces=[];hist=[st.material];a=b=0
    arr=dict(anchor=h)
    end={};extra=0.
    for i in range(1,steps+1):
        st,rec=refine(eng,st,x0,h,local,a,b)
        if rec['accept']:a+=1;b=0
        else:b+=1
        traces.append(rec);hist.append(st.material.copy())
        if develop or i==steps:
            t=clock();pred,info=read_native(st,eng,'cuda')
            tag='u'+str(i)
            end[tag]=dict(**info,fit=fit(st,sigma),accepts=a,elapsed_s=t-tick-extra)
            arr.update({tag+'_'+k:v for k,v in pred.items()})
            extra+=clock()-t
    arr['last_history']=np.array(hist)
    return arr,dict(prior_s=prior_s,prior_time_with_load=hts-tick+prior_s,elapsed_s=clock()-tick,steps=traces,
           endpoints=end,physics_s=eng.physics,rhs=eng.rhs,audits=eng.audit)
def title(group,i):
    if group=='old':return TARGETS[i]
    return {'dev':'val%02d','stress':'ood%04d','seam':'seam%02d'}[group]%i
@torch.inference_mode()
def run(group,i,db,arm):
    setup('cuda');develop=group=='dev'
    if not develop:
        assert (J/'temp/bank').is_dir()
        # The held-band factory in predict() derives its class from models().
        # Explicitly direct it to the same public bank to avoid reassembling 4 bands.
        import inversion
        inversion.models=lambda n,held,backend: fixture_bank.fixed(n)
    if develop:
        assert arm=='A' and i in (0,1,2,3,5,7,9)
        marks=(2,3,5);count=2
    else:
        lock=json.loads((src/'evidence/lock.json').read_text())
        assert arm in lock['arms'][group]
        marks=(lock['block'],);count=lock['step']
    target=title(group,i)
    name=target if develop else target+'_'+str(db)
    out=root6/('dev' if develop else 'results/'+group)
    machine=system('cuda')
    torch.cuda.synchronize()
    t=clock();pc=cpu()
    with np.load(root6/'inputs'/group/(name+'.npz'),allow_pickle=False) as d:
        assert set(d.files)=={'y','sigma'}
        y,sigma=d['y'],float(d['sigma'])
        assert y.shape==(4,24,4,4)
    inp=clock()-t
    feed,x,hist,co=coarse(y,sigma,arm)
    t1=clock()
    op=create_op(1. if arm!='C' else 0.)
    eng=Open(feed,sigma,24,op)
    setup_s=clock()-t1
    for n,st,hb,bl in blocks(eng,x,max(marks)):
        if n not in marks:continue
        t2=clock()
        arr,detail=last(feed,sigma,st,arm,count,develop)
        arr.update(input=feed,coarse_history=hist,block_history=hb,base_material=st.material)
        torch.cuda.synchronize()
        wall=clock()-t
        assert np.max(np.abs(mean12(st.material)-hb[-1].reshape((12,)*3)))<1.e-10
        task=f'val{i:02d}_b{n}' if develop else f'{group}{i:02d}_{db}_{arm}'
        log=dict(idx=i,target=target,snr=db,group=group,arm=arm,sigma=sigma,machine=machine,task=task,coarse=co,
                measurement_s=inp,block_setup_s=setup_s,block=bl,native=detail,b=n,t=count,charged_s=wall,
                native_s=clock()-t2,cpu_s=cpu()-pc,fit_start=fit(st,sigma))
        write_npz(out/(task+'.npz'),**arr)
        log['saved_s']=clock()-t
        write_json(out/(task+'.json'),log)
        print('predicted',task,round(wall,4),max(co['checks']),max(bl['checks']),flush=True)
if __name__=='__main__':
    g,i,db,arm=sys.argv[1:];run(g,int(i),int(db),arm)
