"""Tail-trace upper certificate for all code allocations on a fixed RWG geometry.
For p materials and a rank-k projector P define R=I-P. The detectable rank
of a stack A is no larger than k+tr(R A^T A), hence no larger than
k+sum_f K_f max_c ||J_fc R||_F^2. The code set can be arbitrarily coupled
or sampled with replacement across time; the bound holds for every path.
"""
from assembly import *
from modes import proj,split,scaled
import hardware as h
import csv

S,T=np.triu_indices(12)
A,B=np.triu_indices(4)
scale=.1*N**1.5/h.SIG
def dyads(e,q):
    n=len(e)//3
    P=e.reshape(n,3,12)
    return -.5*q*scale*np.einsum('cvu,cvw->uwc',P,P,optimize=True)[S,T]
def mixers(i):
    X=(i[:,:,A].transpose(0,2,1)[:,:,:,None]*i[:,:,B].transpose(0,2,1)[:,:,None,:])
    m=X[:,:,S,T].copy()
    m[:,:,S!=T]+=X[:,:,T[S!=T],S[S!=T]]
    return m
def code_range(name,f):
    return range(16) if name=='S3' and f!=3. else range(1)
def sweep(z,name,f,block=192,Q=50):
    for r in code_range(name,f):
        for lo in range(0,len(h.CODES),block):
            l,ix=h.states(f,h.CODES[lo:lo+block],r,Q=Q)
            _,ii=h.drive(z,l,ix)
            i=ii*h.gain(name)
            yield r,lo,mixers(i),i
def load(name,f):
    with np.load(prepare(name,f)) as w:return w['zp'],w['e'],complex(w['q'])
def avg_matrix(name,loader=load,Q=50):
    errors=[];S=np.zeros((N**3,N**3))
    for f in h.FS:
        z,e,q=loader(name,f);W=dyads(e,q)
        cov=np.zeros((78,78),complex);count=0
        for r,lo,m,i in sweep(z,name,f,Q=Q):
            n=len(m);m=m.reshape(-1,78)
            if not lo:
                errors.append(rel(m[:10]@W,scale*d.jac(e,i[:1],q)))
            cov+=m.conj().T@m;count+=n
        S+=h.K/count*(W.conj().T@cov@W).real
    assert max(errors)<1.e-12
    return (S+S.T)*.5,max(errors)

def real_spectrum(S):
    s,U=la.eigh(S)
    return s[::-1],U[:,::-1]

def scan(name,k0,k1,P,loader=load,Q=50):
    """Use direct orthogonal projection at the end of the sweep;
    positive sums from that tail avoid subtracting close large energies."""
    vals=[]
    for f in h.FS:
        z,e,q=loader(name,f);W=dyads(e,q)
        tr=P[:,:k1]
        # W R W* via direct residual, Hermitian square root, no rank truncation.
        U=W-(W@tr)@tr.T
        tail=la.qr(U.conj().T,mode='r',overwrite_a=False)[0][:78].conj().T
        coef=np.column_stack([W@P[:,k0:k1],tail])
        nh=len(code_range(name,f))*len(h.CODES)
        scores=np.empty((nh,k1-k0+1))
        for r,lo,m,i in sweep(z,name,f,Q=Q):
            t=r*len(h.CODES)+lo
            a=np.sum(abs(m@coef)**2,axis=1)
            a[:,k1-k0]=a[:,k1-k0:].sum(1)
            scores[t:t+len(m)]=a[:,:k1-k0+1][:,::-1].cumsum(1)[:,::-1]
        idx=scores.argmax(0)
        best=scores[idx,np.arange(len(idx))]
        vals.append((f,best,idx,scores.mean(0)))
    return vals
def build(name,loader=load,Q=50,suffix=""):
    start=d.clock()
    S,err=avg_matrix(name,loader,Q);s,V=real_spectrum(S)
    rank=int(np.sum(s>=1.)); k0=max(rank-6,0);k1=min(rank+36,N**3)
    vals=scan(name,k0,k1,V,loader,Q)
    kk=np.arange(k0,k1+1)
    tails=h.K*np.stack([it[1] for it in vals])
    bound=kk+tails.sum(0)
    loc=int(np.argmin(bound));k=int(kk[loc])
    # Independent verification using uncompressed, explicitly projected
    # material Jacobians at the maximizing codes.
    maxerr=0.; best=[]
    for f,score,idx,mean in vals:
        z,e,q=loader(name,f)
        ri,ci=divmod(int(idx[loc]),len(h.CODES))
        lt,ix=h.states(f,h.CODES[ci][None],ri,Q=Q)
        _,ii=h.drive(z,lt,ix)
        J=scale*d.jac(e,ii*h.gain(name),q)
        u=V[:,:k]; v=J-(J@u)@u.T
        val=la.norm(v)**2
        maxerr=max(maxerr,abs(score[loc]-val)/val)
        best.append(dict(name=name,GHz=f,route=ri,code=ci,trits=''.join(map(str,h.CODES[ci])),
                         candidate_codes=len(h.CODES)*len(code_range(name,f)),
                         k=k,max_one=score[loc],projected_check=val,avg_one=mean[loc]))
    assert maxerr<1e-7
    assert k<k1 and k>k0
    candidate=dict(name=name,suffix=suffix,Q=Q,uniform_fractional_rank=rank,k=k,
                   total_tail=bound[loc]-k,raw_bound=bound[loc],
                   cap=int(np.floor(bound[loc]+1.e-7)),
                   max_direct_rel=maxerr,factor_err=err,
                   orthogonality=rel(V[:,:k].T@V[:,:k],np.eye(k)),**d.runtime(start))
    d.dump(DATA/f'{name}{suffix}_ceiling.json',candidate)
    d.table(DATA/f'{name}{suffix}_maxima.csv',best)
    np.savez_compressed(DATA/f'{name}{suffix}_certificate.npz',V=V[:,:k],expected=s,k=kk,
                        tails=tails,idx=np.stack([it[2] for it in vals]),value=bound)
    print(candidate,flush=True)
    return candidate
if __name__=='__main__':
    kernel()
    for name in sys.argv[1:] or ['S1','S2','S3']:build(name)

