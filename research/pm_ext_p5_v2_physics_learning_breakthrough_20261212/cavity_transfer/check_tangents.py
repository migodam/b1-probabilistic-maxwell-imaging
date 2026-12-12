"""Post-seal independent double calculation of all accepted 12-grid derivatives and joint QPs."""
from runtime import *
from readback import vectors

def proj_by_root(v,m):
    # Independent bisection for 8-variable box projection at a given sum.
    target=8.*m
    q=v[GROUP]
    lo=q.min(1)-4.
    hi=q.max(1)
    for _ in range(58):
        mid=(lo+hi)*.5
        large=np.clip(q-mid[:,None],0.,4.).sum(1)>target
        lo=np.where(large,mid,lo)
        hi=np.where(large,hi,mid)
    return np.clip(q-hi[:,None],0.,4.).ravel()[REV]

def diagnostics(id_,J,m,gram,original):
    # Independent reassembly of both matrices and the child trace from a different direct solve.
    inside=(m>0.)&(m<4.)
    K=J[:,GROUP[inside]]
    gram_real=np.einsum('nij,nik->njk',K.transpose(1,0,2),K.transpose(1,0,2))
    err=float(np.linalg.norm(gram_real-gram[inside])/np.linalg.norm(gram_real))
    raw=np.concatenate([original.real,original.imag],axis=0)
    diff=float(np.linalg.norm(raw-K)/np.linalg.norm(K))
    P=np.eye(8)-np.ones((8,8))/8
    projected=(K@P).reshape(len(J),-1)
    trace=float((projected**2).sum())
    refs=float(np.trace(gram[inside]@P,axis1=1,axis2=2).sum())
    assert np.allclose(trace,refs)
    return dict(object_id=id_,active=int(inside.sum()),trace=trace,ref_trace=refs,gram_rel=err,entry_rel=diff)

def run():
    a=clock();c=cpu()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    design=vectors()
    fine=model(12)
    rows=[];events=[];steps=0;diagnosis=[];checks=[]
    gram=read_npz(OUTPUT/'block_gram.npz',['fit'])['fit']
    independent_jac=read_npz(OUTPUT/'metric_tangent.npz')
    for i,obj in enumerate(OBJECTS):
        # Sharing *only* in this independent post-seal diagnostic and solely for bit-identical states.
        common={}
        obs,load0,_=design[i]
        def independent(v,share):
            nonlocal steps
            key=v.tobytes()
            if key in common:return common[key]
            z,dz=fine.forward(v,jac=True,audit=True)
            sc,dsc=z_to_s(z,dz)
            y,dy=load(sc,ACTIVE[4],load0,dsc)
            K=upper_jac(dy).reshape(-1,len(v))/sigma()
            b=upper(y-obs).ravel()/sigma()
            rr=np.r_[b.real,b.imag]
            J=np.concatenate((K.real,K.imag))
            steps+=1
            out=(rr,J,fine.last_audit['relative_state_residual'])
            if share:common[key]=out
            return out
        for arm in receipt['arms']:
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            trace,qp,misc,info=json.loads(str(x['trace_json']))
            run=[(z,v) for z,v in zip([w for w in trace if w['n']==12],x['probes12']) if z['accepted']]
            assert len(run)==len(x['innovations'])+1
            qs={w['history']:w for w in qp if w['stage']=='details'}
            path=[]
            for k,(z,v) in enumerate(run):
                r,J,eps=independent(v,z['stage']!='details')
                if k:
                    expected=prevJ@(v-prev)
                    err=r-old-expected
                    original=x['innovations'][k-1]
                    events.append(dict(object_id=obj,arm=arm,index=k,stage=z['stage'],pde=eps,
                         secant_gap=np.max(abs(expected-x['secants'][k-1])),error_gap=np.max(abs(err-original))))
                if arm=='C0' and k==len(run)-1:
                    diagnosis.append(diagnostics(obj,J,x['m0'],gram[i],independent_jac['fit_'+str(i)]))
                    # Untuned deterministic direction spanning all seven nonconstant modes.
                    coef=np.cos(np.sqrt(2.)*(np.arange(1728).reshape(216,8)+1.))
                    coef-=coef.mean(1,keepdims=True)
                    scale=np.minimum(x['m0'],4.-x['m0'])
                    d=(coef/2.*scale[:,None]).ravel()[REV]
                    h=2.e-4
                    def wave(w):
                        assert w.min()>=0. and w.max()<=4.
                        z,_=fine.forward(w,audit=True)
                        return upper(load(z_to_s(z)[0],ACTIVE[4],load0)[0]).ravel()
                    plus=wave(v+h*d);minus=wave(v-h*d)
                    tangent=J@d
                    fd=(plus-minus)/(2.*h*sigma())
                    err=np.linalg.norm(tangent-np.r_[fd.real,fd.imag])/max(np.linalg.norm(tangent),1.e-16)
                    diagnosis[-1].update(fd_rel=err,direction=np.linalg.norm(d),response=np.linalg.norm(tangent))
                    checks.append(dict(plus=plus,minus=minus,d=d,h=h,tangent=tangent,noise=sigma()))

                if k in qs:
                    q=qs[k]
                    trial=x['candidates'][q['iteration']]
                    y=r+J@(trial-v)
                    g=J.T@y+8.*(trial-x['guide'])+q['damp']*(trial-v)
                    target=trial-g/(8.+q['damp'])
                    target=proj_by_root(target,x['m0'])
                    path.append(float(np.max(abs(target-trial))))
                old=r;prev=v;prevJ=J
            assert len(path)==len(qs)
            rows.append(dict(object_id=obj,arm=arm,transitions=len(run)-1,qp=len(path),max_qp=max(path,default=0.)))
        print('verified',obj,steps,flush=True)
    save_npz(OUTPUT/'finite_waves.npz',{k:np.stack([e[k] for e in checks]) for k in checks[0]})
    save_csv(BASE/'relinearized.csv',rows)
    save_csv(BASE/'tangent_check.csv',diagnosis)
    save_csv(BASE/'replayed_steps.csv',events)
    summary=dict(transitions=len(events),qps=sum(r['qp'] for r in rows),max_qp=max(r['max_qp'] for r in rows),
          max_secant=max(r['secant_gap'] for r in events),max_error=max(r['error_gap'] for r in events),
          max_pde=max(r['pde'] for r in events),solves=steps,elapsed_s=clock()-a,cpu_s=cpu()-c,at_epoch_s=epoch())
    write_json(BASE/'relinearized.json',as_json(summary))
    print('verified',summary,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
