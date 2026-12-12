"""Independent PEC re-solves after sealing, and linear response of the *predicted* unseen waves.
This worker only needs the legal observations, the geometry and the sealed predictions.
"""
from runtime import *
from network import upper_jac,real_rows
from scipy.linalg import eigvalsh

def run():
    start,c0=clock(),cpu()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    arms=receipt['arms'];n=len(arms)
    pred=read_npz(OUTPUT/'predictions.npz')
    mat=read_npz(OUTPUT/'materials.npz')
    u=pred['u'].reshape(6,n,-1)
    m=pred['x'].reshape(6,n,-1)
    reference=arms.index('C0')
    active=ACTIVE[4]
    responses={'fit':upper(mat['fit']).reshape(6,n,-1),'h1':pred['h1'].reshape(6,n,-1),'h2':upper(pred['h2']).reshape(6,n,-1)}
    linear={g:np.empty((6,n,3,v.shape[-1]),complex) for g,v in responses.items()}
    double={g:np.empty_like(v) for g,v in responses.items()}
    extra=np.empty((6,n,10),complex)
    base_model=model(12);h1_model=model(12,'h1');h2_model=model(12,'h2')
    gamma=read_npz(DATA/'legal.npz',[KEY+'_gamma'])[KEY+'_gamma']
    new=pred['gamma']
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    noise=contract()['conditions'][KEY]['thermal_sigma']
    scores=[];systems=[];guides=[]
    print('SETUP',clock()-start,flush=True)
    for i,obj in enumerate(IDS):
        m0=m[i,reference];u0=u[i,reference]
        assert np.array_equal(u0,full(m0))
        J={}
        for group,matrix in [('fit',base_model),('h1',h1_model),('h2',h2_model)]:
            z,dz=matrix.forward(u0,jac=True,audit=True)
            S,dS=z_to_s(z,dz)
            if group=='h1':
                K=dS[np.ix_([12,13],active)]
            else:
                K=upper_jac(load(S,active,gamma if group=='fit' else new,dS)[1])
            J[group]=K.reshape(-1,len(u0))
        ix=GROUP[(m0>0.)&(m0<4.)].ravel()
        A=real_rows(J['fit'])/noise
        T=A[:,ix].reshape(len(A),-1,8).copy()
        T-=T.mean(2)[:,:,None]
        T=T.reshape(len(A),-1)
        values=np.maximum(0.,eigvalsh(T@T.T,check_finite=False))
        rank=int(np.sum(values>max(values)*1.e-12))
        systems.append(dict(object_id=obj,free_blocks=len(ix)//8,detail_dimension=len(ix)*7//8,
                            resolved_rank=rank,unresolved=len(ix)*7//8-rank,visible_count=int(np.sum(values>PENALTY)),
                            effective_rank=float(np.sum(values/(values+PENALTY))),largest_eigenvalue=float(max(values))))
        # Independently apply the filter using the original complex-double tangent,
        # a dense inverse action and no cached online factorization.
        B=T@T.T+PENALTY*np.eye(len(T))
        Z=np.linalg.solve(B,T)
        for j,arm in enumerate(arms):
            files=read_npz(OUTPUT/f'{obj}_{arm}.npz',['raw_guide','guide'])
            h=files['raw_guide']-u0
            transmitted=files['guide']-u0
            filtered=np.zeros_like(h);filtered[ix]=Z.T@(T@h[ix])
            source,tau,theta=receipt['lock']['policy'][arm]
            expected=theta*h+(1.-theta)*filtered
            contrast=float(np.linalg.norm(h))
            sig=float(np.linalg.norm(A@h))
            remainder=float(np.linalg.norm(h-transmitted))
            guides.append(dict(object_id=obj,arm=arm,norm=contrast,linear_rms=sig/np.sqrt(len(A)),
                    filtered_norm=float(np.linalg.norm(filtered)),transmitted_norm=float(np.linalg.norm(transmitted)),
                    removed_norm=remainder,removed_share=remainder/max(contrast,1e-16),
                    removed_wave_share=float(np.linalg.norm(A@(h-transmitted)))/max(sig,1e-16),
                    check_gap=float(np.max(abs(expected-transmitted)))))
            t=clock()
            z,_=base_model.forward(u[i,j],audit=True)
            double['fit'][i,j]=upper(load(z_to_s(z)[0],active,gamma)[0]).ravel()
            e0=base_model.last_audit['relative_state_residual']
            z,_=h1_model.loaded_volume(u[i,j],np.r_[active,12,13],1.,audit=True)
            double['h1'][i,j]=z_to_s(z)[0][-2:,:4].ravel()
            e1=h1_model.last_audit['relative_state_residual']
            z,_=h2_model.forward(u[i,j],audit=True)
            double['h2'][i,j]=upper(load(z_to_s(z)[0],active,new)[0]).ravel()
            e2=h2_model.last_audit['relative_state_residual']
            z,_=h2_model.loaded_volume(u[i,j],active,(1+new[0])/(1-new[0]),audit=True)
            extra[i,j]=upper(z_to_s(z)[0]).ravel()
            e3=h2_model.last_audit['relative_state_residual']
            rec=dict(object_id=obj,arm=arm,fit_vie=e0,h1_vie=e1,h2_vie=e2,h2_first_vie=e3,
                    h2_first_diff=rms(extra[i,j]-responses['h2'][i,j,:10])/scale)
            direction=full(m[i,j]-m0)
            fine=u[i,j]-u0-direction
            assert max(abs(avg(fine)))<1.e-9
            for g in ('fit','h1','h2'):
                diff=double[g][i,j]-responses[g][i,j]
                rec[g+'_diff']=rms(diff)/(np.sqrt(2.)*noise if g=='fit' else scale)
                dl=J[g]@direction
                dq=J[g]@fine
                linear[g][i,j]=np.stack((dl,dq,responses[g][i,j]-responses[g][i,reference]-dl-dq))
            rec.update(elapsed_s=clock()-t)
            scores.append(rec)
            print('CHECK',obj,arm,float(rec['h1_diff']),float(rec['h2_diff']),flush=True)
    save_csv(BASE/'precision.csv',scores)
    save_csv(BASE/'projection.csv',guides)
    save_csv(BASE/'visibility.csv',systems)
    save_npz(OUTPUT/'double.npz',dict(**double,h2_first=extra))
    save_npz(OUTPUT/'tangent.npz',dict(**linear,parts=['mean','detail','remainder']))
    report=dict(at_epoch_s=epoch(),wall_s=clock()-start,cpu_s=cpu()-c0,count=len(scores),maxima={k:max(x[k] for x in scores)
                for k in ('fit_diff','h1_diff','h2_diff','h2_first_diff','fit_vie','h1_vie','h2_vie','h2_first_vie')})
    write_json(BASE/'precision.json',as_json(report))
    print('CROSSCHECK',report,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
