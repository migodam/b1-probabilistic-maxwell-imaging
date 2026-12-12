"""Independent PEC re-solves after sealing, and linear response of the *predicted* unseen waves.
This worker only needs the legal observations, the geometry and the sealed predictions.
"""
from online import legal
from solver import AXIS,MIXED,first
from runtime import *
from network import upper_jac,real_rows

def run():
    start,c0=clock(),cpu()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    arms=receipt['arms'];n=len(arms)
    pred=read_npz(OUTPUT/'predictions.npz')
    mat=read_npz(OUTPUT/'materials.npz')
    u=pred['u'].reshape(ND,n,-1)
    m=pred['x'].reshape(ND,n,-1)
    reference=arms.index('C0')
    active=ACTIVE[4]
    responses={'fit':upper(mat['fit']).reshape(ND,n,-1),'h1':pred['h1'].reshape(ND,n,-1),'h2':upper(pred['h2']).reshape(ND,n,-1)}
    linear={g:np.empty((ND,n,3,v.shape[-1]),complex) for g,v in responses.items()}
    double={g:np.empty_like(v) for g,v in responses.items()}
    extra=np.empty((ND,n,10),complex)
    base_model=model(12);h1_model=model(12,'h1');h2_model=model(12,'h2')
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    noise=contract()['conditions'][KEY]['thermal_sigma']
    scores=[];diag=[];metrics={}
    gram={g:np.empty((ND,216,8,8)) for g in responses}
    print('SETUP',clock()-start,flush=True)
    for i,obj in enumerate(OBJECTS):
        _,gamma,_=legal(i);new=pred['gamma'][i];group_name='replay' if i<6 else 'new'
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
        # Independent, unprojected active-block port tangents from all three readouts.
        cells=GROUP[(m0>0.)&(m0<4.)]
        for g in responses:
            metrics[g+'_'+str(i)]=J[g][:,cells]/(noise if g=='fit' else HOLDOUT_SIGMA)
        # Per-cell Gram matrices from the exact real measurement Jacobian, normalized by real-component sigma.
        for g in responses:
            a=J[g][:,GROUP]/(noise if g=='fit' else HOLDOUT_SIGMA)
            G=a.transpose(1,2,0).conj()@a.transpose(1,0,2)
            gram[g][i]=G.real

        Jm=J['fit'][:,IND].reshape(J['fit'].shape[0],216,8).sum(2)/noise
        diag.append(np.sum(abs(Jm)**2,axis=0))
        for j,arm in enumerate(arms):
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
            rec=dict(object_id=obj,panel=group_name,arm=arm,fit_vie=e0,h1_vie=e1,h2_vie=e2,h2_first_vie=e3,
                    h2_first_diff=rms(extra[i,j]-responses['h2'][i,j,:10])/scale)
            assert np.array_equal(m[i,j],m0)
            direction=(first(u[i,j]-u0)@AXIS.T).ravel()[REV]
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
    save_npz(OUTPUT/'metric_tangent.npz',metrics)
    save_csv(BASE/'precision.csv',scores)
    save_npz(OUTPUT/'double.npz',dict(**double,h2_first=extra,chi_diag=np.stack(diag)))
    save_npz(OUTPUT/'tangent.npz',dict(**linear,parts=['axial','mixed','remainder']))
    save_npz(OUTPUT/'block_gram.npz',dict(**gram,ids=OBJECTS,idx=GROUP,arm='C0',sigma_real=np.array([noise,HOLDOUT_SIGMA,HOLDOUT_SIGMA])))
    report=dict(at_epoch_s=epoch(),wall_s=clock()-start,cpu_s=cpu()-c0,count=len(scores),maxima={k:max(x[k] for x in scores)
                for k in ('fit_diff','h1_diff','h2_diff','h2_first_diff','fit_vie','h1_vie','h2_vie','h2_first_vie')})
    write_json(BASE/'precision.json',as_json(report))
    print('CROSSCHECK',report,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
