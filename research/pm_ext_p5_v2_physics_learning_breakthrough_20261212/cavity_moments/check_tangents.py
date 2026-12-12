"""Post-seal independent double calculation of all accepted 12-grid derivatives and joint QPs."""
from runtime import *
from readback import vectors

def basis():
    signs=np.array(list(itertools.product([-1.,1.],repeat=3)))
    a,b,c=signs.T
    return signs,np.column_stack((a*b,a*c,b*c,a*b*c))

def proj_by_root(v,m):
    # Independent bisection on the dual level, in physical voxel units.
    radius=np.minimum(m,4.-m)
    S,H=basis()
    q=v[GROUP]@S/8.
    mag=abs(q)
    lo=np.zeros_like(radius)
    hi=mag.max(1)
    for _ in range(58):
        mid=(lo+hi)*.5
        large=np.maximum(0.,mag-mid[:,None]).sum(1)>radius
        lo=np.where(large,mid,lo)
        hi=np.where(large,hi,mid)
    z=np.sign(q)*np.maximum(0.,mag-hi[:,None])
    return (m[:,None]+z@S.T).ravel()[REV]

def diagnostics(id_,J,m,gram):
    S,H=basis();inside=(m>0.)&(m<4.)
    K=J[:,GROUP[inside]]
    A=(K@S/np.sqrt(8.)).reshape(len(J),-1)
    B=(K@H/np.sqrt(8.)).reshape(len(J),-1)
    gram_real=np.einsum('nij,nik->njk',K.transpose(1,0,2),K.transpose(1,0,2))
    err=float(np.linalg.norm(gram_real-gram[inside])/np.linalg.norm(gram_real))
    def stats(P,Q):
        u,s,_=np.linalg.svd(P,full_matrices=False)
        # Same ridge as physical proposal, no damping, no column selection.
        weight=s*s/(s*s+8.)
        conditional=1.-float((weight[:,None]*(u.T@Q)**2).sum())/float((Q*Q).sum())
        return float(weight.sum()),conditional
    df_a,cond_b=stats(A,B)
    df_b,cond_a=stats(B,A)
    all_df,_=stats(np.concatenate([A,B],axis=1),A)
    ea=float((A*A).sum());eb=float((B*B).sum())
    return dict(object_id=id_,active=int(inside.sum()),first=ea,other=eb,ratio=ea/(ea+eb),
                gram_rel=err,df_first=df_a,df_mixed=df_b,df_full=all_df,conditional_first=cond_a,conditional_mixed=cond_b)


def run():
    a=clock();c=cpu()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    design=vectors()
    fine=model(12)
    rows=[];events=[];steps=0;diagnosis=[]
    gram=read_npz(OUTPUT/'block_gram.npz',['fit'])['fit']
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
                    diagnosis.append(diagnostics(obj,J,x['m0'],gram[i]))
                if k in qs:
                    q=qs[k]
                    trial=x['candidates'][q['iteration']]
                    y=r+J@(trial-v)
                    g=J.T@y+8.*(trial-x['guide'])+q['damp']*(trial-v)
                    target=trial-g/(8.+q['damp'])
                    if arm=='N':
                        target=project(target[GROUP],x['m0']).ravel()[REV]
                    else:
                        target=proj_by_root(target,x['m0'])
                    path.append(float(np.max(abs(target-trial))))
                old=r;prev=v;prevJ=J
            assert len(path)==len(qs)
            rows.append(dict(object_id=obj,arm=arm,transitions=len(run)-1,qp=len(path),max_qp=max(path,default=0.)))
        print('verified',obj,steps,flush=True)
    save_csv(BASE/'relinearized.csv',rows)
    save_csv(BASE/'visibility_ridge.csv',diagnosis)
    save_csv(BASE/'replayed_steps.csv',events)
    summary=dict(transitions=len(events),qps=sum(r['qp'] for r in rows),max_qp=max(r['max_qp'] for r in rows),
          max_secant=max(r['secant_gap'] for r in events),max_error=max(r['error_gap'] for r in events),
          max_pde=max(r['pde'] for r in events),solves=steps,elapsed_s=clock()-a,cpu_s=cpu()-c,at_epoch_s=epoch())
    write_json(BASE/'relinearized.json',as_json(summary))
    print('verified',summary,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
