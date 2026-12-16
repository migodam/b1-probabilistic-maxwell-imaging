"""Replay the already tabulated cuts. The compensation maps, the prior used
to order vectors and all integer cuts are read from the old NPZ files.
No changed objective is used to search for a new projector.
"""
from b_model import *

def archive_replay(family,ops):
    mixed=np.zeros((632,632))
    for M,H in ops:
        Z=la.block_diag(H,np.eye(120))
        Y=M.reshape(-1,198)
        mixed+=(20./6561)*(Z.conj().T@(Y.conj().T@Y)@Z).real
    mixed=.5*(mixed+mixed.T)
    arrays={}
    details=[]
    maxima=[]
    for item in family:
        X=item.X
        r=item.src['cuts']
        basis=np.vstack((np.eye(512),X))
        F=basis.T@mixed@basis+item.prior*X.T@X
        hi,lo=int(r[-1]),int(r[0])
        assert np.array_equal(r,np.arange(lo,hi+1))
        V=la.eigh((F+F.T)*.5)[1][:,::-1][:,:hi]
        V=la.qr(V,mode='economic')[0]
        orth=la.norm(V.T@V-np.eye(hi))
        span=la.norm(item.U-V[:,:item.trace]@(V[:,:item.trace].T@item.U))
        assert orth<1e-10 and span<1.e-6,(item.key,orth,span)
        arrays[item.key+'_V']=V
        last=X-(X@V)@V.T
        extra=item.prior*(la.norm(last)**2+np.r_[np.sum(abs(X@V[:,lo:])**2,axis=0)[::-1].cumsum()[::-1],0.])
        worst=np.zeros((4,len(r)))
        which=np.zeros_like(worst,dtype=int)
        direct=np.zeros_like(worst)
        for j,(M,H) in enumerate(ops):
            Z=H if item.mode=='known' else np.vstack([H,X])
            H0=Z-(Z@V)@V.T
            L=la.qr(H0.conj().T,mode='r')[0][:len(Z)].conj().T
            block=np.c_[Z@V[:,lo:],L]
            cost=np.empty((len(M),len(r)))
            for i in range(0,len(M),256):
                z=M[i:i+256,:,:len(Z)].reshape(-1,len(Z))@block
                sq=(abs(z)**2).reshape(-1,10,block.shape[1]).sum(1)
                sq[:,hi-lo]=sq[:,hi-lo:].sum(1)
                cost[i:i+len(sq)]=sq[:,hi-lo::-1].cumsum(1)[:,::-1]
            which[j]=cost.argmax(axis=0)
            worst[j]=cost.max(axis=0)
            for t,(k,ix) in enumerate(zip(r,which[j])):
                w=V[:,:k]
                J=M[ix,:,:len(Z)]@Z
                direct[j,t]=abs(la.norm(J-J@w@w.T)**2-worst[j,t])
                # A symmetric cavity can have multiple (numerically) tied codes.
                old=int(item.src['maxat'][j,t]) if 'maxat' in item.src else None
                gap=cost[ix,t]-cost[old,t] if old is not None else None
                if old is not None:
                    assert gap<1.e-7,(item.key,k,j,old,ix,gap)
                maxima.append(dict(certificate=item.key+'_k'+str(k),MHz=TONES[j],states=6561,maximum=worst[j,t],
                                   argmax=ix,code=code(CODES[ix]),versus_direct=direct[j,t],archived_index=old,
                                   archived_code=code(CODES[old]) if old is not None else '',
                                   archived_code_deficit=gap,runner_up_gap=cost[ix,t]-np.partition(cost[:,t],-2)[-2]))
        tail=K*worst.sum(0)
        bounds=r+extra+tail
        err=abs(bounds-item.src['bounds'])
        print('Replayed cuts',item.key,lo,hi,'max discrepancy',float(max(err)),'stored span',span,flush=True)
        assert max(err)<1.e-6 and direct.max()<1.e-8
        if 'maxcost' in item.src:
            assert np.max(abs(worst-item.src['maxcost']))<1.e-6
            print('Alternate maximizing code IDs',np.sum(which!=item.src['maxat']),flush=True)
        arrays[item.key+'_maxima']=worst
        arrays[item.key+'_indices']=which
        arrays[item.key+'_cuts']=r
        for t,k in enumerate(r):
            details.append(dict(certificate=item.key+'_k'+str(k),solver=item.meta['solver'],background='sphere',
                                method=item.mode,origin=item.origin,trace_D=k,prior_term=extra[t],tail=tail[t],
                                bound1=bounds[t],cap1=int(np.floor(bounds[t])),archived=item.src['bounds'][t],
                                absolute_error=err[t],max_full_error=direct[:,t].max(),orth_F=orth,
                                original_span_F=span,archived_P=int(k==item.trace)))
    return details,maxima,arrays
