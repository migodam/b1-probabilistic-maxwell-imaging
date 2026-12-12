"""Online decisions. No material generator, instrument state, or held waves are imported."""
from common import *
def decide(pub,observed,pending,raw,dwell,snr,k,arm):
    # All inputs, including pending, arrive as copies. No reference to future waves.
    ta=perf_counter()
    n=len(observed)
    assert len(raw)==n and len(dwell)==n+len(pending)
    order=np.r_[observed,pending]
    sg=predict_sigma(snr,dwell)
    Y=((realwave(raw)-pub['wave0'][observed])/sg[:n,None]).ravel()
    Z=(pub['J'][order]/sg[:,None,None]).reshape(-1,216)
    J=Z[:20*n]
    H=pub['prior']+J.T@J
    chol=cho_factor(H,lower=True,check_finite=False)
    mean=cho_solve(chol,J.T@Y,check_finite=False)
    if len(pending):
        U=Z[20*n:]
        # The scheduled, as yet unobserved batch contributes to preposterior covariance only.
        chol=cho_factor(H+U.T@U,lower=True,check_finite=False)
    var=np.diag(cho_solve(chol,np.eye(216),check_finite=False)).copy()
    robust=not arm.startswith('exploit')
    score=np.maximum(mean,0)**2
    if arm.endswith('_bias'):score=score.reshape(6,6,6)[::-1].ravel()
    focused=score/score.sum() if score.sum()>0 else np.full(216,1/216)
    weight=.75*focused+.25/216 if robust else focused
    tb=perf_counter()
    mask=np.ones(N,dtype=bool);mask[order]=False
    # A nominal future dwell sets the look-ahead, actual elapsed time sets the readout noise.
    scale=predict_sigma(snr,t0(k))**2
    prec=1/var
    chosen=[];gains=[]
    for j in range(BATCH):
        gain=np.log1p(pub['FI']*(1/(scale*prec)))@weight
        if j==0 and robust:
            i=next(int(i) for i in pub[f'empty_{snr}_{k}'] if mask[i])
        else:
            gain[~mask]=-np.inf
            i=int(np.argmax(gain))
        chosen.append(i)
        mask[i]=False
        gains.append(float(gain[i]))
        prec+=pub['FI'][i]/scale
    ids=np.asarray(chosen,dtype=int)
    packet=pub['codes'][ids].astype(np.uint8,order='C').tobytes()
    stats=dict(posterior_s=tb-ta,rank_s=perf_counter()-tb,gain=sum(gains),n_candidates=N,
               eligible=N-len(order),new_fullwave_solves=0,n_reserved=int(robust))
    return ids,packet,mean,var,weight,stats
