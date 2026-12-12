"""Read-only diagnostic on four selected states. Run after both batches on the same Colab."""
from campaign import *
from scipy import linalg as la
from scipy.fft import ifftn
from threadpoolctl import threadpool_limits

ROOT=OUT/'verification'
def rel(A,B):return float(la.norm(A-B)/max(la.norm(B),1e-25))
def eig(A):return la.eigvals(A,overwrite_a=True,check_finite=False)
def verify(t,a,b,seed):
    p=OUT/t/a
    checkseal(p/'fit_seal.json')
    result=ROOT/t/a
    if (result/'diagnostic_seal.json').exists():
        checkseal(result/'diagnostic_seal.json')
        return
    result.mkdir(exist_ok=True,parents=True)
    with np.load(p/'sealed.npz') as z:xf=z['chi'].astype(float).ravel()
    rng=np.random.default_rng(seed)
    opt=Settings()
    x=cp.asarray(xf,'f')
    idx=active(x)
    N=b.n**3
    t0=clock()
    measured=host(b.mask)
    h=host(b.H)
    cols=host(idx)
    sel=(cols[:,None]*3+np.arange(3)).ravel()
    gram=[]
    s=b.audit(x,idx,True)
    loaded=Direction(b,s,x,a,opt,b.size)
    opened=Direction(b,s,x,a.replace('Port-Cayley','Cayley').replace('Port-CIE','Soft-CIE'),opt,b.size)
    d=loaded.info['d']
    table=dict(target=t,arm=a,f_MHz=b.f,gamma=opt.gamma,beta=opt.beta,dimension=len(sel),
               nonzero=len(cols),d=d,rhs0=int(measured[:,0].sum()),seed=seed,full_dofs=3*N)
    src_keys=np.unique(b.k[:,1:3],axis=0)
    table.update(tx_az=int(src_keys[0,0]),tx_polar=int(src_keys[0,1]))
    X=np.repeat(xf,3)
    Q=1+(-1j*opt.gamma if 'Cayley' in a else opt.beta)*X
    R=host(s.R).astype(complex)
    coupling=(R*X)@h.T
    dref=opt.eta/max(la.norm(coupling,2),.005*N)
    table['d_rel']=rel(d,dref)
    cov=(R*abs(Q)**2)@R.conj().T/(N*opt.soft)
    for v,label,gain in [(loaded,'loaded',d),(opened,'open',0.)]:
        actual=host(v.M)
        expect=np.zeros_like(actual,dtype=complex)
        cond=[]
        for i,active_rows in enumerate(measured.T):
            subs=np.ix_(active_rows,active_rows)
            B=np.eye(active_rows.sum())+1j*gain*coupling[subs]
            C=B@B.conj().T+cov[subs]
            expect[i][subs]=la.inv(C)
            cond.append(np.linalg.cond(C))
        expect*=measured.sum()/np.trace(expect,axis1=1,axis2=2).real.sum()
        table[label+'_M_rel']=rel(actual,expect)
        table[label+'_max_cond']=float(max(cond))
        table[label+'_leakage']=float(abs(actual*~measured.T[:,:,None]).max())
    # Independent host-side integrated kernel assembly and exact reciprocal LU.
    k=b.green.kernel
    coords=np.array(np.unravel_index(cols,(b.n,)*3)).T
    delta=(coords[:,None]-coords[None,:])%k.pad
    st=ifftn(k.hat,axes=(0,1,2))
    samples=st[tuple(delta.transpose(2,0,1))]
    G=samples[:,:,[[0,1,2],[1,3,4],[2,4,5]]].transpose(0,2,1,3).reshape(len(sel),len(sel))
    table['green_rel']=rel(host(b.green.matrix(idx)),G)
    Xs=X[sel];q=Q[sel]
    I=np.eye(len(sel),dtype=complex)
    A=I-Xs[:,None]*G
    af=la.lu_factor(A)
    take=measured[:,0]
    hh=h[take][:,sel]
    Rref=la.lu_solve(af,hh.T,trans=1).T
    table['receive_total_rel']=rel(R[take][:,sel],Rref)
    E0=host(b.tx[0])[sel];obs=host(b.data)[take,0]
    J=la.lu_solve(af,Xs*E0)
    E=E0+G@J
    e=hh@J-obs
    table['physical_rel']=rel(host(s.pred)[take,0],hh@J)
    table['physical_res']=rel(A@J,Xs*E0)
    table['field_seconds']=clock()-t0
    z=rng.standard_normal(len(cols));z/=la.norm(z)
    direction=np.zeros_like(xf);direction[cols]=z
    a1=np.repeat(z,3)
    u=(rng.standard_normal(len(sel))+1j*rng.standard_normal(len(sel)))/np.sqrt(len(sel))
    r=rng.standard_normal(len(e))+1j*rng.standard_normal(len(e))
    dual=np.zeros(measured.shape,complex);dual[take,0]=r
    for op,label,gain in [(loaded,'loaded',d),(opened,'open',0.)]:
        K=1j*gain*Xs[:,None]*hh.T
        Estar=E-1j*gain*(hh.T@e)/q
        expected=Rref@(Estar*a1)
        raw=host(op.jv(cp.asarray(direction,'f')))
        table[label+'_jv_rel']=rel(raw[take,0],expected)
        table[label+'_masked_jv']=float(abs(raw[~measured]).max())
        got=host(op.jh(cp.asarray(dual,'F')))[cols]/op.w
        right=((Rref.conj().T@r)*Estar.conj()).real.reshape(-1,3).sum(axis=1)
        table[label+'_jh_rel']=rel(got,right)
        table[label+'_adj_rel']=float(abs(np.vdot(raw[take,0],r).real-z@got)/(la.norm(r)*la.norm(expected)))
        def chart(x0,j0):
            fac=1+(-1j*opt.gamma if 'Cayley' in a else opt.beta)*x0
            return (j0-x0*(E0+G@j0-1j*gain*hh.T@(hh@j0-obs)))/fac
        eps=1e-5
        fd=(chart(Xs+eps*a1,J+eps*u)-chart(Xs-eps*a1,J-eps*u))/(2*eps)
        table[label+'_directional_rel']=rel(q*fd,(A+K@hh)@u-Estar*a1)
    table['validation_seconds']=clock()-t0
    spec={}
    for label,gain in [('open',0.),('loaded',d)]:
        tic=clock()
        operator=G-1j*gain*(hh.T@hh)
        beta=opt.beta;gamma=opt.gamma
        C=(Xs/(1+beta*Xs))[:,None]*(operator+beta*I)
        U=I-2j*gamma*la.solve(operator+1j*gamma*I,I)
        S=(1+1j*gamma*Xs)/(1-1j*gamma*Xs)
        DR=.5*(I+S[:,None]*U)
        for key,val in [('Born',Xs[:,None]*operator),('CIE',C),('DR_support',DR)]:
            vals=eig(val)
            spec[label+'_'+key]=vals
            table[label+'_rho_'+key]=float(abs(vals).max())
        table[label+'_Im_min']=float(la.eigvalsh((operator-operator.conj().T)/(2j),subset_by_index=(0,0))[0])
        table[label+'_seconds']=clock()-tic
        print(t,a,label,table[label+'_rho_Born'],table[label+'_rho_CIE'],table[label+'_rho_DR_support'],clock()-tic)
    table['seconds']=clock()-t0
    table['source_arm_hash']=digest(p/'sealed.npz')
    np.savez_compressed(result/'spectrum.npz',**spec)
    save_json(result/'diagnostic.json',table)
    seal(result,'diagnostic_seal',['spectrum.npz','diagnostic.json'])
if __name__=='__main__':
    inputs();all_sealed()
    with threadpool_limits(limits=1):
        for i,t in enumerate(TARGETS):
            b=train(t,24,[7250])[0]
            for h,a in enumerate(('Port-Cayley','Port-CIE')):
                verify(t,a,b,20261212+2*i+h)
            del b
    zip_file('endpoints',[ROOT])
    print('all endpoints done')

