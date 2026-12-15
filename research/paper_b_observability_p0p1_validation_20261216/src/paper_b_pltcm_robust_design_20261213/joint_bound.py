"""Trace witnesses after nuisance removal. Projectors are checked against all codes.
The response derivative pair is always taken after subtraction of the empty response.
"""
from common_b import *
sys.path.insert(0,str(HERE/'projection'))
import tangent as t
import geometry as geo
import scope
# Use the projection branch for the independent impedance derivatives.
out=OUT/'joint';out.mkdir(exist_ok=True)
S,T=np.triu_indices(12);A,B=h.U
amp=.1*np.sqrt(512)
def load_terms(f):
    dest=out/f'input_{f}.npz'
    if dest.exists():return dict(np.load(dest))
    start=d.clock()
    work=Path(os.environ.get('PB_PROJ',str(SCR.parent/'projection')))
    scope.SCR=work;geo.SCR=work;t.SCR=work
    if not (t.prefix('S1',f)/'assembly_v2.json').exists():
        raise RuntimeError('Rebuild the projection branch geometry first, or use distributed input coefficients.')
    a=assembled('S1',f)
    z,e,dz=t.scatter('S1',f,a,d.ball(8))
    p=e.reshape(512,3,12)
    W=-.5*a[-1]*amp/h.SIG*np.einsum('cvu,cvw->uwc',p,p,optimize=True)[S,T]
    safe(dest,W=W,dz=dz,z=z,z0=a[0],e=e,q=a[-1],**d.runtime(start))
    return dict(np.load(dest))
def raw(f,inputs,codes):
    c=np.asarray(codes);n=len(c);l,ix=h.states(f,c)
    sx,j=h.drive(inputs['z'],l,ix);s0,j0=h.drive(inputs['z0'],l,ix)
    def mix(i):
        m=i[:,:,A].transpose(0,2,1)[:,:,S]*i[:,:,B].transpose(0,2,1)[:,:,T]
        m[:,:,S!=T]+=(i[:,:,A].transpose(0,2,1)[:,:,T[S!=T]]*i[:,:,B].transpose(0,2,1)[:,:,S[S!=T]])
        return m
    L=mix(j);L0=mix(j0)
    dz=inputs['dz']
    geom=.5*(L@dz[1,:,S,T]-L0@dz[0,:,S,T])
    # Derivative under perturbations of ESR and branch phase. Same bank across tones.
    ii=np.arange(n)[:,None]
    bank=np.full((n,12),2 if f<3.01 else (1 if f<3.4 else 0))
    bank[:,d.hidden]=c
    du=.5*(j[:,:,A]*j[:,:,B]-j0[:,:,A]*j0[:,:,B]).transpose(0,2,1)
    esr=du*.1*h.components(f).real[bank][:,None]
    dphi=1j*np.deg2rad(1.)*(l*l-2500)/100
    dphi[ii,ix]=0
    mat=np.eye(12)[ix]
    ph=du*dphi[:,None]+1j*np.deg2rad(1.)*h.upper(sx-s0)[:,:,None]*(mat[:,A]+mat[:,B])
    el=(np.stack([esr,ph],axis=-1)[:,:,:,None,:]*np.eye(3)[bank][:,None,:,:,None]).reshape(n,10,72)
    return np.concatenate((L,np.concatenate((geom,el),axis=-1)/h.SIG),axis=-1)
def catalog(f):
    inp=load_terms(f)
    path=SCR/f'mix{f}.npy'
    if not path.exists():
        y=np.lib.format.open_memmap(path,mode='w+',dtype=complex,shape=(6561,10,198))
        for i in range(0,6561,100):y[i:i+100]=raw(f,inp,h.CODES[i:i+100])
        del y
    return np.load(path,mmap_mode='r'),inp
def profile():
    F=np.zeros((632,632));rows=[];pb=[];pa=[]
    for f in h.FS:
        M,inp=catalog(f)
        m=M.reshape(-1,198)
        Z=la.block_diag(inp['W'],np.eye(120))
        F+=(20/6561)*((Z.conj().T@(m.conj().T@m))@Z).real
        c,_,w=h.plan('S1',f)
        o=raw(f,inp,c)*np.sqrt(w)[:,None,None]
        A0=o[:,:,:78].reshape(-1,78)@inp['W']
        B0=o[:,:,78:].reshape(-1,120)
        ii=h.drive(inp['z'],*h.states(f,c))[1]
        A1=d.jac(inp['e'],ii,complex(inp['q']))*np.repeat(np.sqrt(w),10)[:,None]*amp/h.SIG
        rows.append(dict(f=f,Aerr=d.rel(A0,A1)))
        pa.append(A0);pb.append(B0)
    by=d.real(np.vstack(pb));ax=d.real(np.vstack(pa))
    ref=np.load(Path(os.environ.get('PB_PROJ_DATA',HERE/'projection/data'))/'sphere_S1.npz')
    err=d.rel(by,ref['matrix'])
    assert err<1e-7 and max(u['Aerr'] for u in rows)<1e-9,err
    d.dump(out/'consistency.json',dict(Berr=err,blocks=rows))
    return .5*(F+F.T)
def solve(F,ridge):
    T=F[512:,512:]
    val,U=la.eigh(T)
    if ridge<0:X=np.zeros((120,512));K=0
    else:
        good=(val+ridge)>(val[-1]+ridge)*1e-11
        X=-(U[:,good]/(val[good]+ridge))@(U[:,good].T@F[512:,:512])
        K=int(good.sum())
    prior=max(ridge,0)
    U=np.vstack([np.eye(512),X])
    P=U.T@F@U+prior*X.T@X
    vals,V=la.eigh((P+P.T)*.5);V=V[:,::-1]
    ranks=np.arange(22,71);lo=ranks[0];hi=ranks[-1]
    C=V[:,:hi]
    extra=prior*(la.norm(X-X@C@C.T)**2+np.r_[np.sum((X@C[:,lo:])**2,axis=0)[::-1].cumsum()[::-1],0.])
    scores=[];worst=[]
    for f in h.FS:
        M,inp=catalog(f)
        W=np.vstack([inp['W'],X])
        rem=W-W@C@C.T
        Q=la.qr(rem.conj().T,mode='r')[0][:198,:].conj().T
        fac=np.column_stack((W@C[:,lo:],Q))
        v=np.zeros((len(M),len(ranks)))
        for i in range(0,len(M),80):
            y=(M[i:i+80].reshape(-1,198)@fac).reshape(-1,10,fac.shape[-1])
            a=np.sum(abs(y)**2,axis=1)
            a[:,hi-lo]=a[:,hi-lo:].sum(1)
            v[i:i+80]=a[:,:hi-lo+1][:,::-1].cumsum(1)[:,::-1]
        scores.append(v.max(0));worst.append(v.argmax(0))
    Bnd=ranks+extra+h.K*np.sum(scores,axis=0)
    winner=Bnd.argmin();cut=ranks[winner];P=C[:,:cut]
    best=np.array(worst)[:,winner]
    test=[]
    for f,i,q in zip(h.FS,best,scores):
        inp=load_terms(f)
        m=raw(f,inp,h.CODES[i:i+1])[0]
        J=m[:,:78]@inp['W']+m[:,78:]@X
        test.append(abs(la.norm(J-J@P@P.T)**2-q[winner]))
    assert max(test)<1e-7 and la.norm(P.T@P-np.eye(cut))<1e-9
    safe(out/f'ridge_{ridge}.npz',X=X,P=P,cuts=ranks,extra=extra,maxcost=scores,maxat=worst,bounds=Bnd)
    return dict(prior=ridge,rank_theta=K,cut=cut,extra=extra[winner],bound=Bnd[winner],cap=int(Bnd[winner]+1e-7),
        max_codes=' '.join(map(str,best)),check=max(test),orth=la.norm(P.T@P-np.eye(cut)))
if __name__=='__main__':
    start=d.clock();F=profile()
    print('F built',d.runtime(start),flush=True)
    rows=[]
    for ridge in [-1,0,3]:
        r=solve(F,ridge);rows.append(r);print(r,flush=True)
        d.table(out/'witness.csv',rows)
    d.dump(out/'cost.json',d.runtime(start))
