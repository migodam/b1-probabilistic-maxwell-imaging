"""C3: characterized TLN and four accessible channels. +jwt, reciprocal single-frequency."""
from rfcore import *
import itertools
from scipy.linalg import expm
from scipy.linalg import solve as linsolve
from functools import lru_cache
from numpy.linalg import svd
n=16;k=4;p=12
NSTR=103;NTRAIN=223;NFIT=235;NTOTAL=267;NH=5
COND=['ideal','diagonal','static','varying','locked']
METHODS=['monitor16','once','active5']
u,v4=np.triu_indices(4);ii,jj=np.triu_indices(16)
pairs=np.array(list(itertools.combinations(range(12),2)))
pi,pj=pairs.T
swapix=np.array([[0,1,2,4+i] for i in range(12)])
tap=.82
def template():
    L=np.zeros((NSTR,p,p),complex)
    I=np.eye(p)
    for i in range(p):
        L[1+i,i,i]=tap;L[13+i,i,i]=-tap
    for l,(i,j) in enumerate(pairs):
        L[25+l,i,i]=L[25+l,j,j]=tap
    return L
def random_L(rng,N):
    x=np.zeros((N,p,p),complex)
    for j in range(N):
        x[j]=np.diag(.81*np.exp(2j*np.pi*rng.integers(0,6,p)/6))
        # Known two-port couplers as well as individual terminations
        for h in range(0,10,2):
            if rng.random()<.35:
                x[j,h:h+2,h:h+2]=np.exp(2j*np.pi*rng.random())*np.array([[.13j,.72],[.72,.13j]])
    return x
def model(S,L,flip=True,jac=False):
    B=S[:k,k:];C=S[k:,k:]
    X=solve(np.eye(p)-L@C,L@B.T)
    W=S[:k,:k]+B@X
    if flip:W[91:103]=S[swapix[:,:,None],swapix[:,None,:]]
    if not jac:return W
    A=np.empty((len(L),16,4),complex);A[:,:4]=np.eye(4);A[:,4:]=X
    if flip:A[91:103]=np.eye(n)[swapix].transpose(0,2,1)
    # Jacobian on the symmetric independent coefficients, without conjugation.
    AT=t(A)
    J=np.einsum('bki,blj->bklij',AT,AT)
    J=J[:,u,v4]
    jac=(J[:,:,ii,jj]+J[:,:,jj,ii])/(1.+(ii==jj))
    return W,np.ascontiguousarray(jac)
def bare_mother(rng,offset):
    # Same generator and call order as parent_rf.make_dut in Pillar 1.
    q,_=np.linalg.qr(rng.standard_normal((16,16)))
    return (q*(rng.uniform(.56,1.07,16)+offset+1j*rng.uniform(-.36,.36,16)))@q.T
def design():
    start=tick();rng=np.random.default_rng(131224)
    nom=np.stack([cy(bare_mother(rng,.09)) for _ in range(3)])
    L=np.concatenate([template(),random_L(rng,64)])
    plist=[np.arange(n)]+[rng.permutation(n) for _ in range(5)]
    a=[]
    for j,P in enumerate(plist):
        h=[]
        for S in nom:
            _,J=model(S[P][:,P],L,True,True)
            A=J.reshape(-1,len(ii));G=A.conj().T@A
            h.append(np.sum(inv(G).diagonal().real*(2-(ii==jj).astype(float))))
        a.append(dict(index=j,order=' '.join(map(str,P)),mean=np.mean(h),worst=max(h),
                      risk=.5*(np.mean(h)+max(h))))
    j=np.argmin([r['risk'] for r in a]);w,c=tick()-start
    for r in a:r.update(selected=int(r['index']==j),total_wall=w,total_cpu=c)
    write('design.csv',a)
    return plist[j]
def noise(r,shape):
    z=r.normal(size=shape)+1j*r.normal(size=shape)
    return np.triu(z)*1.e-4/np.sqrt(2)+t(np.triu(z,1))*1.e-4/np.sqrt(2)
def transform(W,tau,mode,lock):
    # A matched lossless mixing section plus a passive, normalized shunt.
    t0=np.asarray(tau);K=np.eye(4,k=1)+np.eye(4,k=-1);K/=np.linalg.norm(K,2)
    slow=np.diag([1.,-.51,.73,.28])
    theta={'ideal':0,'diagonal':0,'static':.085,'varying':.085+.15*t0,'locked':.085+.15*t0+.065*lock}[mode]
    b={'ideal':0,'diagonal':0,'static':.025,'varying':.025+.035*t0,'locked':.025+.035*t0+.022*lock}[mode]
    a=t0*.12 if mode in ['diagonal','varying','locked'] else t0*0
    d,Q=np.linalg.eigh(K)
    M=(Q*np.exp(-1j*np.asarray(theta)[...,None,None]*d))@Q.T
    M=np.exp(-1j*a[...,None,None]*np.diag(slow)[:,None])*M
    V=1j*np.asarray(b)[...,None,None]*(1.2*np.eye(4)-K)
    return M@cy(cy(W)+V)@t(M)
def acquire():
    P=design();rng=np.random.default_rng(6122222)
    L=np.concatenate([template(),random_L(rng,NTOTAL-NSTR)])
    R=random_L(rng,16);times=np.linspace(0,1,NH)
    tau=np.empty(NTOTAL);tau[rng.permutation(NFIT)]=np.linspace(.001,.999,NFIT)
    tau[NFIT:]=np.linspace(.01,.99,NTOTAL-NFIT)
    locks=rng.uniform(-1,1,NTOTAL);mr=rng.uniform(-1,1,16);cr=np.array([0,-.37,.22,-.7,.63,1])
    for d0 in range(15):
        r=np.random.default_rng(71000+100*n+d0);bare_mother(r,0.)
        S0=cy(bare_mother(r,.09));S=S0[P][:,P]
        W=model(S,L);mon=model(S,R,False);Y=cy(S[:4,:4]);cal=cy(np.concatenate([Y+standards(4),series(Y,.65)[None]]))
        e=noise(rng,W.shape);em=noise(rng,(NH,16,4,4));ec=noise(rng,(NH,6,4,4))
        for mode in COND:
            ident=f'c3_d{d0:02d}_{mode}'
            wp=transform(W,tau,mode,locks)
            mp=transform(mon[None],times[:,None],mode,mr[None])
            cp=transform(cal[None],times[:,None],mode,cr[None])
            save(D/'legal'/(ident+'.npz'),data=(wp+e)[:NFIT],L=L[:NFIT],check=L[NFIT:],tau=tau[:NFIT],
                 checkpoints=times,mon=mp+em,cal=cp+ec,order=P)
            save(D/'truth'/(ident+'.npz'),S=S,hold=W[NFIT:],raw=wp[NFIT:],t=tau[NFIT:],noisy=wp[NFIT:]+e[NFIT:])
    # A passive twin at the first three always-accessible ports, including switched reads.
    a=np.diag([.045,.065,.080,0.])
    V16=np.zeros((16,16));V16[:4,:4]=a
    S2=cy(cy(S)+V16)
    Z2=model(S2,L)
    save(D/'truth'/'c3_twin.npz',S=S,S2=S2,L=L,V=a,Z1=cy(cy(W)+a),Z2=Z2)
def correction(mon):
    ref=mon[0]
    i,j=np.triu_indices(4,1)
    C=np.sum(mon[:,:,i,j]*ref[None,:,i,j].conj(),axis=1)/np.sum(abs(ref[:,i,j])**2,axis=0)
    factors=(np.log(abs(C))+1j*np.unwrap(np.angle(C),axis=0))@np.linalg.pinv(np.eye(4)[i]+np.eye(4)[j]).T
    G=np.exp(factors);B=np.diagonal(mon-G[:,None,:,None]*ref*G[:,None,None,:],axis1=-2,axis2=-1).mean(axis=1)
    return factors,B
def weights(mon):
    er=[]
    for j in range(mon.shape[1]):
        for l in range(1,NH-1):
            f,B=correction(np.delete(mon[[0,l-1,l+1]],j,axis=1))
            g=np.exp((f[1]+f[2])*.5)
            pred=g[:,None]*mon[0,j]*g+np.diag((B[1]+B[2])*.5)
            er.append(mon[l,j]-pred)
    vel=np.mean(abs(np.stack(er)[:,u,v4])**2,axis=0)
    ref=np.median(vel)
    return np.clip(np.sqrt(ref/np.maximum(vel,.01*ref)),.01,10)
def interp(a,tau):
    s=tau*(NH-1);idx=np.minimum(s.astype(int),NH-2)
    return a[idx]+(a[idx+1]-a[idx])*(s-idx).reshape((-1,)+(1,)*(a.ndim-1))
def pre(data,tau,mon,cal):
    w=weights(mon)
    if cal is not None:
        m=chart(standards(4),cal[:,:5])
        base=decode(m,cal[:,0]);h=sym(base-decode(m,cal[:,5]))
        Y=recover(h,.65)-base
    if cal is None or len(cal)==1:
        f,B=correction(mon);g=np.exp(-interp(f,tau))
        out=(data-interp(B,tau)[:,:,None]*np.eye(4))*g[:,None,:]*g[:,:,None]
        if cal is not None:out=cy(Y[0]+decode(m[0],out))
    else:
        idx=np.minimum((tau*(NH-1)).astype(int),NH-2);f=(tau*(NH-1)-idx)[:,None,None]
        out=cy((1-f)*(Y[idx]+decode(m[idx],data))+f*(Y[idx+1]+decode(m[idx+1],data)))
    return sym(out),w

def startbank(Y,w):
    # Fourth channel is routed to each hidden port while all unobserved ports are matched.
    # First three entries and diagonal are directly observed. Last row by weighted scalar LS.
    Z=Y[91:103]
    B=np.zeros((4,12),complex);B[:3]=Z[:,:3,3].T;d=Z[:,3,3]
    diff=Y[1:25]-Y[0]
    g=np.array([tap,-tap])[:,None];coef=1/(1/g-d)
    a=coef[:,:,None]*B[:3].T
    wt=w[[3,6,8]] # ordered (0,3),(1,3),(2,3)
    B[3]=(a.conj()*diff.reshape(2,12,4,4)[:,:,:3,3]*wt**2).sum((0,2))/np.maximum(1e-15,(abs(a*wt)**2).sum((0,2)))
    C=np.diag(d)
    F=np.linalg.pinv(np.stack([B[:,pi].T,B[:,pj].T],-1))
    # Double-load identity: pinv(Bij)(W-A)pinv(Bij)^T=(I/tap-Cij)^(-1)
    vals=-np.linalg.pinv(F@(Y[25:91]-Y[0])@t(F))[:,0,1]
    C[pi,pj]=C[pj,pi]=vals
    full=block(Y[0],B,B.T,C)
    approx=block(Y[0],B,B.T,0*C)
    out=[full,approx]+[block(Y[0],a*B,a*B.T,0*C) for a in [.5,1.5]]
    rng=np.random.default_rng(3791)
    for j in range(3):
        N=sym(rng.normal(size=approx.shape)+1j*rng.normal(size=approx.shape))
        out.append(approx+.02*norm(approx)/norm(N)*N)
    U,s,Vh=svd(np.stack(out))
    return sym((U*np.minimum(1.,s)[:,None,:])@Vh)
def refine(S,L,Y,w,project=False):
    y=Y[:,u,v4]
    best=lambda S:np.mean(abs((Y[NTRAIN:,u,v4]-model(S,L[NTRAIN:],False)[:,u,v4])*w)**2)
    rec=[]
    for m in [NSTR,NTRAIN]:
        yy=y[:m];LL=L[:m]
        keep=(best(S),S);lam=1.e-3
        for _ in range(4):
            W,J=model(S,LL,True,True)
            r=((yy-W[:,u,v4])*w).ravel()
            J=(J*w[None,:,None]).reshape(-1,len(ii))
            F=J.conj().T@J;h=J.conj().T@r
            reg=np.maximum(F.diagonal().real,1e-8)*lam
            if project:
                scale=1/np.sqrt(np.maximum(F.diagonal().real,1e-8))
                sol=scale*linsolve(scale[:,None]*(F+np.diag(reg))*scale,h*scale,assume_a='pos',check_finite=False)
            else:
                sol=linsolve(F+np.diag(reg),h,assume_a='pos',check_finite=False)
            ds=np.zeros_like(S);ds[ii,jj]=ds[jj,ii]=sol
            dot=np.vdot(h,sol).real
            cost=np.vdot(r,r).real
            for b in range(9):
                frac=.5**b
                cand=S+frac*ds
                if project:
                    U,s,Vh=svd(cand);cand=sym((U*np.minimum(s,.999999))@Vh)
                R=(yy-model(cand,LL)[:,u,v4])*w
                if np.vdot(R,R).real<=cost-2.e-4*dot*frac:
                    S=cand;lam=lam*(.5 if b==0 else 2)
                    break
            else:break
            val=best(S)
            if val<keep[0]:keep=(val,S)
            if norm(ds)*frac<1e-7:break
        rec.append(keep[0]);S=keep[1]
    return S,rec
def estimate(L,Y,w,project=False):
    init=startbank(Y,w)
    results=[refine(s,L,Y,w,project) for s in init]
    logs=np.array([val for s,val in results])
    j=np.argmin(logs[:,1])
    return results[j][0],j,logs
def runone(idx):
    out=[]
    for mode in COND:
        ident=f'c3_d{idx:02d}_{mode}'
        z=unpack(D/'legal'/(ident+'.npz'));saveit={}
        for key,r,s in [('monitor16',16,0),('once',10,1),('active5',10,5)]:
            start=tick()
            Ys,w=pre(z['data'],z['tau'],z['mon'][:,:r],z['cal'][:s] if s else None)
            S,j,logs=estimate(z['L'],Ys,w)
            held=model(S,z['check'],False)
            elapsed=tick()-start
            out.append(dict(id=ident,method=key,condition=mode,dut=idx,estimate=int(j),validation=logs[j,-1],
                       reads=NFIT+r*NH+s*6,wall=elapsed[0],cpu=elapsed[1]))
            saveit.update({key:S,key+'_wave':held,key+'_validation':logs,key+'_weights':w,key+'_corrected':Ys})
        save(D/'pred'/(ident+'.npz'),**saveit)
        print(ident,[round(r['wall'],2) for r in out[-3:]],flush=True)
    (D/f'c3_locked_{idx}.json').write_text(json.dumps(out))
def score():
    items=[]
    for d0 in range(15):
        for a in json.loads((D/f'c3_locked_{d0}.json').read_text()):
            f=a['id']+'.npz';key=a['method']
            pred=unpack(D/'pred'/f);t0=unpack(D/'truth'/f);S=t0['S'];a0=pred[key]
            y=pred[key+'_wave'];ref=t0['hold']
            a.update(S_pct=err(a0,S),hidden_pct=err(a0[4:,4:],S[4:,4:]),
                     wave_pct=100*np.linalg.norm(y-ref)/np.linalg.norm(ref),
                     wave_max=err(y,ref).max(),sigma1=norm2(a0))
            items.append(a)
    write('access.csv',items)
    x=unpack(D/'truth'/'c3_twin.npz')
    write('twin16.csv',[dict(S_pct=err(x['S2'],x['S']),all_states=len(x['L']),wave_diff=norm(x['Z1']-x['Z2']).max(),
                     sigma1=norm2(x['S']),sigma2=norm2(x['S2']))])
def norm2(a):return np.linalg.norm(a,2)
if __name__=='__main__':
    import sys
    from concurrent.futures import ProcessPoolExecutor
    if 'acquire' in sys.argv:acquire()
    if 'predict' in sys.argv:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('PAPERC_JOBS','3'))) as pool:
            list(pool.map(runone,range(15)))
    if 'score' in sys.argv:score()
