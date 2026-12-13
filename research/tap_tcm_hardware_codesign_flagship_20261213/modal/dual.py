"""Convex rank upper certificate, plus a feasible fractional Fisher lower
value for the capped-trace relaxation. No lower bound on rank is implied.
"""
from ceiling import *
# Columns of W are real-parameter sensitivities represented in complex port coordinates.
def residual_scores(profiles,W,U):
    resid=W-(W@U)@U.T
    L=la.qr(resid.conj().T,mode='r')[0][:78].conj().T
    return np.concatenate([np.sum(abs(m@L)**2,axis=(1,2)) for m in np.array_split(profiles,18)])
def configs():
    data=[]
    for f in h.FS:
        z,e,q=load('S1',f)
        W=dyads(e,q)
        M=np.empty((len(h.CODES),10,78),complex)
        for _,lo,m,i in sweep(z,'S1',f):M[lo:lo+len(m)]=m
        data.append((W,M))
    return data
def raw_info(profile,W):
    mat=profile@W
    return (mat.conj().T@mat).real
def powers(scores):
    return h.K*scores.max(axis=1).sum(),h.K*len(h.FS)*scores.max()
def improve(n=96,free=False):
    label="S1_flex" if free else "S1_dual"
    start=d.clock()
    avg,_=avg_matrix('S1')
    ops=configs()
    D=np.zeros_like(avg);cost=np.zeros((len(h.FS),len(h.CODES)))
    best=float('inf');record=[];cumulative=0
    for j in range(n):
        vals,U=real_spectrum(avg)
        k=int((vals>=1.).sum());U=U[:,:k]
        relaxation=float(np.minimum(vals,1.).sum())
        if k<1:raise RuntimeError
        scores=np.stack([residual_scores(M,W,U) for W,M in ops])
        qk,fk=powers(scores)
        # The mixture is a witness even with a finite iteration budget.
        weight=j+1.
        cumulative+=weight
        D+=weight*(U@U.T)
        cost+=weight*scores
        qm,fm=powers(cost/cumulative)
        mean_k=np.trace(D)/cumulative
        new=(fm if free else qm)+mean_k
        record.append(dict(round=j,cut=k,relaxed_primal=relaxation,
                    projector_bound=qk+k,mixed_bound=qm+mean_k,mixed_free_bound=fm+mean_k,
                    projector_free_bound=fk+k,mean_cut=mean_k))
        if new<best:
            saveD=D/cumulative
            savecost=cost/cumulative
            chosen=j;best=new
        selected=scores.argmax(axis=1)
        if free:
            f=int(np.argmax(scores.max(axis=1)))
            W,m=ops[f]
            extreme=h.K*len(h.FS)*raw_info(m[selected[f]],W)
        else:
            extreme=sum(h.K*raw_info(m[c],W) for c,(W,m) in zip(selected,ops))
        gamma=1./(j+6.)
        avg=(1-gamma)*avg+gamma*extreme
        if j%4==0 or j==n-1:print(j,k,relaxation,new,fm+mean_k,flush=True)
    assert best>=max(row['relaxed_primal'] for row in record)-1.e-5
    data=DATA/(label+'.npz')
    np.savez_compressed(data,D=saveD,maxima=savecost.max(1),
                 maximizers=savecost.argmax(1),selected=chosen)
    d.table(DATA/(label+'.csv'),record)
    summary=check(ops,label)
    summary.update(best_primal=max(row['relaxed_primal'] for row in record),iterations=n,
               chosen=chosen,**d.runtime(start))
    d.dump(DATA/(label+'.json'),summary)
    print(summary,flush=True)
def check(ops=None,label='S1_dual'):
    # Direct local formula with no dependence on the original mixed scores.
    u=np.load(DATA/(label+'.npz'));D=u['D']
    s=la.eigvalsh(D)
    assert s.min()>-1e-10 and s.max()<1+1e-10
    # Roundoff cushion puts the matrix inside the closed interval.
    D=(D+1.e-10*np.eye(len(D)))/(1+2.e-10)
    C=np.eye(len(D))-D
    if ops is None:ops=configs()
    val=[]
    for W,M in ops:
        K=(W@C)@W.conj().T
        one=np.concatenate([(m@K*m.conj()).real.sum((1,2)) for m in np.array_split(M,12)])
        val.append(max(one))
    val=np.array(val)
    diff=max(abs(val-u['maxima']))
    bound=np.trace(D)+h.K*sum(val);free=np.trace(D)+h.K*len(h.FS)*max(val)
    return dict(total=bound,cap=int(np.floor(bound+1.e-6)),free=free,free_cap=int(np.floor(free+1.e-6)),
          trace_D=np.trace(D),max_psd=np.max(s),min_psd=np.min(s),maxima=val,max_shift=diff)
if __name__=='__main__':
    kernel()
    if '--verify' in sys.argv:
        for label in ['S1_dual','S1_flex']:print(check(label=label))
    else:
        improve()
        improve(free=True)

