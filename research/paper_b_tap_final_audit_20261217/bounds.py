"""Uniform-mixture cut family followed by exact finite-code support evaluation.
All actions evaluated at unit dwell. Real nuisance coefficients shared across f and c.
"""
from pb_ops import *

def all_actions(y,f,cplx):
    m=np.empty((len(CODES),10,198),complex)
    for i in range(0,len(CODES),192):
        m[i:i+192]=act(y,f,CODES[i:i+192],'sphere')
    w=W(y,'sphere')
    if cplx:w=np.c_[w,-1j*w]
    return m.reshape(-1,198),w

def boundfile(case):return OUT/'bounds'/f'{case}.npz'

def run(case):
    path=boundfile(case)
    if path.exists():return
    t=stat()
    tag,cplx=definition(case)
    p=1024 if cplx else 512
    F=np.zeros((p+120,p+120))
    ops={}
    for f in TONES:
        m,w=all_actions(field(tag,'S1',f),f,cplx)
        packed=la.block_diag(w,np.eye(120))
        gram=m.conj().T@m
        F+=20/len(CODES)*(packed.conj().T@gram@packed).real
        ops[f]=(m,w)
    F=.5*(F+F.T)
    V=F[p:,p:]
    b,u=la.eigh(V)
    cut=np.arange(0,145)
    hi=cut[-1]
    out=dict(F=F,cut=cut)
    for mode,lam in zip(MODES,[-1.,0.,3.]):
        tau=stat()
        X=np.zeros((120,p))
        if lam>=0:
            keep=(b+lam)>(b[-1]+lam)*1.e-11
            X=-(u[:,keep]/(b[keep]+lam))@(u[:,keep].T@F[p:,:p])
        U=np.vstack((np.eye(p),X))
        A0=U.T@F@U+max(lam,0)*X.T@X
        D=la.eigh((A0+A0.T)*.5,driver='evd')[1][:,::-1][:,:hi]
        ortho=la.norm(D.T@D-np.eye(hi))
        assert ortho<1e-10
        # QR for the exact residual after the largest retained prefix.
        def tail(Y):
            h=Y@D
            z=Y-h@D.T
            return h,z
        h,z=tail(X)
        penalty=np.r_[np.sum(h*h,axis=0)[::-1].cumsum()[::-1],0.]+np.sum(z*z)
        maxima=[];idx=[];err=[];directs=[]
        for f,(m,w) in ops.items():
            H=np.vstack((w,X)) if lam>=0 else w
            M=m[:,:len(H)]
            h,z=tail(H)
            L=la.qr(z.conj().T,mode='r',check_finite=False)[0][:len(H)].conj().T
            # Evaluate all prefix tails, no subtraction of two large energies.
            R=np.ascontiguousarray(np.c_[h,L])
            costs=np.empty((len(CODES),len(cut)))
            for start in range(0,len(CODES),384):
                a=M[start*10:(start+384)*10]@R
                v=(a.real*a.real+a.imag*a.imag).reshape(-1,10,R.shape[1]).sum(1)
                v[:,hi]=v[:,hi:].sum(1)
                costs[start:start+384]=v[:,hi::-1].cumsum(1)[:,::-1]
            which=np.argmax(costs,axis=0)
            maxc=costs[which,cut]
            # Direct uncompressed matrix on every single winning state and cut.
            alt=np.empty(len(cut))
            for j in np.unique(which):
                y=field(tag,'S1',f)
                mm=act(y,f,CODES[j:j+1],'sphere')[0]
                J=mm[:,:78]@w+mm[:,78:]@X
                H0=J@D
                for k in np.flatnonzero(which==j):
                    alt[k]=la.norm(J-H0[:,:k]@D[:,:k].T)**2
            delta=np.abs(maxc-alt)
            assert (delta/(1.+alt)).max()<5.e-9,(case,f,delta.max())
            maxima.append(maxc);idx.append(which);err.append(delta);directs.append(alt)
        info=dict(case=case,basis=mode,states=len(CODES)*4,trace_min=0,trace_max=int(hi),
                  orthogonality=ortho,**cost(t))
        out.update({mode+'_'+k:v for k,v in dict(X=X,D=D,prior=penalty,best=np.array(maxima),code=np.array(idx),
                checks=np.array(err),direct=np.array(directs),meta=json.dumps(info)).items()})
        print('all codes',case,mode,round(cost(tau)['wall_s'],1),round(np.min(cut+20*np.sum(maxima,axis=0)+max(lam,0)*penalty),6),flush=True)
    out['elapsed']=json.dumps(cost(t))
    save(path,**out)

def envelope(data,mode,tau,allrows=None,case=None):
    # The zero and both uniform regression witnesses remain legally usable for L=0 or L=3I.
    candidates=[]
    for base in (['known'] if mode=='known' else MODES):
        g=data[base+'_best']
        prior=data[base+'_prior']*(3 if mode=='soft' else 0)
        values=data['cut']+(20*g.sum(0)+prior)/(tau*tau)
        i=int(values.argmin())
        assert i<len(values)-1
        k=int(data['cut'][i])
        candidates.append((float(values[i]),base,k,float(prior[i]),float(20*g[:,i].sum())))
        if allrows is not None:
            for j,cut in enumerate(data['cut']):
                allrows.append(dict(case=case,assembly=mode,basis=base,tau=tau,k=int(cut),
                  prior=prior[j],tail=20*g[:,j].sum(),bound=values[j],cap=int(np.floor(values[j]+1e-6))))
    u,b,k,pr,tail=min(candidates)
    return dict(upper=u,cap=int(np.floor(u+1.e-6)),basis=b,k=k,prior=pr,tail=tail,
                native=next(a[0] for a in candidates if a[1]==mode))
def solve(case):
    spectra(case);run(case)
    return case
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('spawn').Pool(int(os.environ.get('JOBS','2'))) as pool:
        for done in pool.imap_unordered(solve,sys.argv[1:]):print('solved',done,flush=True)

