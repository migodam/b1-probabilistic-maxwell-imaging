"""Post-seal independent double calculation of all accepted 12-grid derivatives and joint QPs."""
from runtime import *
from readback import vectors

def run():
    a=clock();c=cpu()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    design=vectors()
    fine=model(12)
    rows=[];events=[];steps=0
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
            innovations=[];path=[]
            for k,(z,v) in enumerate(run):
                r,J,eps=independent(v,z['stage']!='details')
                if k:
                    expected=prevJ@(v-prev)
                    err=r-old-expected
                    original=x['innovations'][k-1]
                    events.append(dict(object_id=obj,arm=arm,index=k,stage=z['stage'],pde=eps,
                         secant_gap=np.max(abs(expected-x['secants'][k-1])),error_gap=np.max(abs(err-original))))
                    innovations.append(err)
                if k in qs:
                    q=qs[k]
                    trial=x['candidates'][q['iteration']]
                    y=r+J@(trial-v)
                    if q['weight_used']:
                        E=np.column_stack(innovations)/np.sqrt(k)
                        y-=E@np.linalg.solve(np.eye(k)+E.T@E,E.T@y)
                    g=J.T@y+8.*(trial-x['guide'])+q['damp']*(trial-v)
                    target=trial-g/(8.+q['damp'])
                    if arm=='N':
                        target=project(target[GROUP],x['m0']).ravel()[REV]
                    else:
                        target=np.clip(target,0.,4.)
                        mask=(x['m0']==0.)|(x['m0']==4.)
                        target[GROUP[mask]]=x['u0'][GROUP[mask]]
                    path.append(float(np.max(abs(target-trial))))
                old=r;prev=v;prevJ=J
            assert len(path)==len(qs)
            rows.append(dict(object_id=obj,arm=arm,transitions=len(innovations),qp=len(path),max_qp=max(path,default=0.)))
        print('verified',obj,steps,flush=True)
    save_csv(BASE/'relinearized.csv',rows)
    save_csv(BASE/'replayed_steps.csv',events)
    summary=dict(transitions=len(events),qps=sum(r['qp'] for r in rows),max_qp=max(r['max_qp'] for r in rows),
          max_secant=max(r['secant_gap'] for r in events),max_error=max(r['error_gap'] for r in events),
          max_pde=max(r['pde'] for r in events),solves=steps,elapsed_s=clock()-a,cpu_s=cpu()-c,at_epoch_s=epoch())
    write_json(BASE/'relinearized.json',as_json(summary))
    print('verified',summary,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
