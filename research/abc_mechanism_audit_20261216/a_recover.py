"""Read-only archive callbacks. Cache accepted curvature, replace it only on stored acceptance.
Held-channel predictions in this file are evaluated for fixed archive rows only."""
from a_cpu import *
def replay(sy,train,b,r,m):
    nm=name(b,r,m);q=dict(np.load(A/'data/fit'/(nm+'.npz')))
    with np.load(W/'input/data/train'/(key(b,r)+'.npz')) as z:S=z['S']
    task=Pair(train,op.obs(S).unsqueeze(2));task.refresh=False
    tv=TV(8,.0016);plan=op.schedule('DBIM' if m=='DBIM' else 'Port',6)
    steps=[];sens=[]
    for a,(j,k,sec) in enumerate(q['clock']):
        j=int(j);k=int(k)
        if k:steps.append({s:cpu(v) for s,v in details(H,g,x,lam).items()})
        st=Batch(sy,rt(q['states'][a]))
        st.sys=train;st.W=st.W[:,:6];st.T=st.T[:,:6];st.X=st.X[:,:6]
        if not a: task.configure(m,st if m=='Frozen' else None)
        if not k:
            task.start(*plan[j-1][:3]);lam=t.full_like(st.error,.3)
        J,y,e=task.reduced(st)
        value,grad,Q=tv.evaluate(st.x,True)
        z=value+op.sq(y).sum(-1);r0=(J.mT@y[...,None]).squeeze(-1)+.5*grad
        B=(J.float().mT@J.float()).double()+.5*Q
        raw=task.raw(st)[0]
        sens.append(dict(raw=cpu(raw),aux=cpu(z),field_error=cpu(e),T=st.all,corrections=st.its))
        if not k:
            H=B;g=r0;x=st.x;f=rt(q['aux'][a])
            # Diagnostic free step at re-evaluation. No proposal is counted at k=0.
            no=details(H,g,x,lam);steps.append({s:cpu(v) for s,v in no.items()})
        else:
            z0=rt(q['aux'][a]);ok=z0<f
            lam=(lam*t.where(ok,.43,5.5)).clamp(1.e-6,1.e9)
            H=t.where(ok[:,None,None],B,H);g=t.where(ok[:,None],r0,g)
            x=t.where(ok[:,None],st.x,x);f=t.where(ok,z0,f)
        del st,J,Q
    y={s:np.stack([it[s] for it in rows]) for rows in (steps,sens) for s in rows[0]}
    print('trace',nm,'raw',abs(y['raw']-q['raw']).max(),'aux',abs(y['aux']-q['aux']).max(),flush=True)
    return y
def recover():
    assert len(json.loads((OUT/'locked.json').read_text()))==4
    for b in BANDS:
        st=time.perf_counter();sy=setup(b,True)
        train=type(sy).__new__(type(sy));train.__dict__.update(sy.__dict__)
        for attr in ['G','B','D','alpha']:setattr(train,attr,getattr(sy,attr)[:,:6])
        train.B=train.B[...,:16];train.D=train.D[...,:16,:16];train.f=train.f[:6];train.nf=6
        setup_s=time.perf_counter()-st
        print('field cache',b,setup_s,flush=True)
        for m,r in itertools.product(MAIN,range(2)):
            out=OUT/f'trace_{name(b,r,m)}.npz'
            if out.exists():continue
            st=time.perf_counter();ct0=time.process_time()
            z=replay(sy,train,b,r,m)
            np.savez_compressed(out,**z)
            costs=dict(**gpu(),wall=time.perf_counter()-st,cpu=time.process_time()-ct0,setup=setup_s,threads=threads)
            out.with_suffix('.json').write_text(json.dumps(costs));print('cost',costs,flush=True)
            setup_s=0.
        del sy,train
if __name__=='__main__':recover()
