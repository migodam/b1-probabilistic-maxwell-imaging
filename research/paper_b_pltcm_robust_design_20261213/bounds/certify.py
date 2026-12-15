"""Certified threshold-rank intervals for fixed discrete cavity contracts.
No labels and no unknown object echoes. All searches over D are optional:
only the final all-state maximum, never the screened pool, certifies the result.
"""
from cavities import *
from dataclasses import dataclass
@dataclass(frozen=True)
class Trial:
    name:str
    shape:str='box'
    m:int=12
    a:int=4
    L:int=3
    fs:tuple=F
    bg:str='air'
    @property
    def K(self):return T/self.a/len(self.fs)
    @property
    def count(self):return self.L**(self.m-self.a)
def grid():
    return [Trial('flat'),Trial('roof','roof'),Trial('prism','poly'),
            Trial('one',fs=(3.15,)),Trial('narrow',fs=(3.,3.15)),
            Trial('uniform',bg='uniform'),Trial('offset',bg='offset'),
            Trial('two_drives',a=2),Trial('eight_drives',a=8),
            Trial('binary',L=2),Trial('four_states',L=4),
            Trial('p8_binary',m=8,L=2),Trial('p16_binary',m=16,L=2),
            Trial('p8_2',m=8,L=2,fs=(3.15,)),Trial('p8_3',m=8,L=3,fs=(3.15,)),
            Trial('p8_4',m=8,L=4,fs=(3.15,))]
def levels(f,L):
    q=h.components(f).imag
    if L==2:return q[[0,-1]]
    if L==3:return q
    if L==4:return np.array([q[0],.5*(q[0]+q[1]),q[1],q[2]])
    return np.linspace(q[0],q[-1],L)
def norm2(x):
    return np.sum(x.real*x.real+x.imag*x.imag,axis=(-2,-1))
def adj(M):return M.conj().T
class State:
    def __init__(self,t,arm,f):
        self.t=t;self.f=f;self.arm=arm
        p=OUT/(cname(t.shape,arm,t.m,f,t.bg)+'.npz')
        with np.load(p) as a:self.z,self.e,self.q=a['z'],a['e'],complex(a['q'])
        act=apertures(arm,t.m)[-1]
        if t.a==8:act=act+[0,3,6,9]
        if t.a==2:act=act[::2]
        self.act=np.array(act,dtype=int)
        self.hid=np.array([i for i in range(t.m) if i not in act])
        self.r,self.s=np.triu_indices(t.m)
        self.i,self.j=np.triu_indices(t.a)
        self.nz=self.r!=self.s
        self.eye=np.eye(t.m);self.P=self.eye[:,act]
        Y=self.e.reshape(N**3,3,t.m)
        self.W=-.5*self.q*scale*np.einsum('cvu,cvw->uwc',Y,Y,optimize=True)[self.r,self.s]
        self.x=levels(f,t.L)
        self.codes=np.indices((t.L,)*len(self.hid),dtype=np.int8).reshape(len(self.hid),-1).T
        assert len(self.codes)==t.count
    def system(self,X):
        g=np.zeros((len(X),self.t.m),complex)
        g[:,self.act]=50+h.tune(self.f)
        g[:,self.hid]=1.5+(1/50+1j)*X
        return self.z[None]+g[:,:,None]*self.eye
    def current(self,ids):
        return 2*np.sqrt(50)*np.linalg.solve(self.system(self.x[self.codes[ids]]),self.P)
    def mixer(self,I):
        a,b=I[:,:,self.i].transpose(0,2,1),I[:,:,self.j].transpose(0,2,1)
        mul=a[:,:,:,None]*b[:,:,None,:]
        out=mul[:,:,self.r,self.s].copy()
        out[:,:,self.nz]+=mul[:,:,self.s[self.nz],self.r[self.nz]]
        return out
    def stream(self,block=256):
        for lo in range(0,self.t.count,block):
            sl=slice(lo,lo+block)
            yield sl,self.mixer(self.current(sl))
    def direct(self,ids):
        return scale*d.jac(self.e,self.current(ids),self.q)
    def average(self):
        U=np.zeros((len(self.r),len(self.r)),complex)
        for sl,m in self.stream():
            a=m.reshape(-1,len(self.r))
            U+=adj(a)@a
        return self.t.K/self.t.count*(adj(self.W)@U@self.W).real
    def factor(self,R):
        # For M R, a thin right-unitary change preserves the Frobenius norm.
        return adj(la.qr(adj(R),mode='r',check_finite=False)[0][:len(self.r)])
    def tails(self,V,lo,hi):
        W=self.W
        residual=W-W@V[:,:hi]@V[:,:hi].T
        coef=np.column_stack([W@V[:,lo:hi],self.factor(residual)])
        y=np.empty((self.t.count,hi-lo+1))
        for sl,m in self.stream():
            B=m@coef
            b=np.sum(B.real*B.real+B.imag*B.imag,axis=1)
            b[:,hi-lo]=b[:,hi-lo:].sum(1)
            y[sl]=b[:,:hi-lo+1][:,::-1].cumsum(1)[:,::-1]
        return y
    def full_energy(self,H):
        coef=self.factor(self.W@H)
        y=np.empty(self.t.count)
        for sl,m in self.stream():y[sl]=norm2(m@coef)
        return y
def eig(M):
    lam,V=la.eigh((M+M.T)*.5,check_finite=False)
    return lam[::-1].copy(),V[:,::-1].copy()
def projector(M):
    lam,V=eig(M);k=int((lam>=1.).sum())
    return lam,V[:,:k]
def stack(ops,idx,w=None):
    u=len(idx[0])
    if w is None:w=np.full((len(ops),u),ops[0].t.K/u)
    assert np.allclose(w.sum(1),ops[0].t.K,rtol=1.e-10,atol=1.e-10)
    return d.real(np.vstack([op.direct(ids)*np.repeat(np.sqrt(q),len(op.i))[:,None] for op,ids,q in zip(ops,idx,w)]))
def inspect(A):
    pair=A.reshape(len(A),-1,N)
    odd=((pair[:,:,:N//2]-pair[:,:,::-1][:,:,:N//2])/np.sqrt(2)).reshape(len(A),-1)
    # Direct SVD rather than Gram to retain the small odd residuals.
    s=la.svdvals(A);o=la.svdvals(odd)
    return int(sum(s>=1)),int(sum(o>=1)),o[0],s,o
def shot(ops):
    arm=ops[0].arm
    ii=[];ww=[]
    for op in ops:
        c,r,w=h.plan('S1' if arm=='S' else 'S2',op.f)
        assert np.all(r==0)
        ii.append(np.ravel_multi_index(c.T,(3,)*8));ww.append(w)
    return stack(ops,np.array(ii),np.array(ww))
def span_support(t,ops,avg):
    lam,V=eig(avg);r=int((lam>=1.).sum())
    lo=max(0,r-4);hi=min(N**3,r+64)
    rows=[];maxima=[];ids=[];samples=[]
    for op in ops:
        score=op.tails(V,lo,hi)
        top=min(24,t.count)
        cand=np.argpartition(-score,top-1,axis=0)[:top,:]
        samples.append(np.unique(cand))
        ids.append(score.argmax(0));maxima.append(score.max(0))
    raw=np.arange(lo,hi+1)+t.K*np.sum(maxima,axis=0)
    pick=np.argmin(raw);k=lo+pick
    assert k<hi and k>lo,(t,k)
    maxids=np.array(ids)[:,pick]
    maxima=np.array(maxima)[:,pick]
    e=0.
    for op,j,x in zip(ops,maxids,maxima):
        A=op.direct([j])
        ref=la.norm(A-A@V[:,:k]@V[:,:k].T)**2
        e=max(e,abs(ref-x))
    assert e<1.e-7
    return lam,V[:,:k],maxids,maxima,e,samples
def pool_search(t,ops,base,samples,steps=20):
    # Restrict only the witness search. Subsequent verification takes every state.
    pools=[op.mixer(op.current(pool)) for op,pool in zip(ops,samples)]
    mass=np.zeros_like(base);hist=[];record=[];S=base.copy()
    for j in range(steps):
        lam,V=projector(S)
        mass+=(j+1)*(V@V.T)
        nxt=np.zeros_like(S)
        chosen=[]
        for op,m,pool in zip(ops,pools,samples):
            W=op.W;g=op.factor(W-W@V@V.T)
            p=int(np.argmax(norm2(m@g)))
            chosen.append(pool[p]);A=m[p]@W
            nxt+=t.K*(adj(A)@A).real
        gamma=1/(6+j)
        S=(1-gamma)*S+gamma*nxt
        hist.append(chosen);record.append([len(V.T),np.minimum(lam,1.).sum()])
    D=mass/(steps*(steps+1)/2)
    return D,np.array(hist).T,np.array(record)
def verifyD(ops,D):
    # Move into the interior and form the square root of I-D.
    ev=la.eigvalsh(D)
    assert ev.min()>-1.e-10 and ev.max()<1+1.e-10
    eye=np.eye(len(D))
    D=(D+1.e-10*eye)/(1+2.e-10)
    H=np.linalg.cholesky(eye-D)
    assert la.norm(H@H.T-(eye-D))<1.e-8
    ids=[];ma=[];error=0.
    for op in ops:
        energy=op.full_energy(H);i=int(energy.argmax())
        A=op.direct([i]);direct=la.norm(A@H)**2
        error=max(error,abs(direct-energy[i]))
        ids.append(i);ma.append(energy[i])
    assert error<1.e-7
    return np.trace(D),np.array(ids),np.array(ma),error
def contract(t,arm):
    start=d.clock();tag=t.name+'_'+arm
    ops=[State(t,arm,f) for f in t.fs]
    avg=sum(op.average() for op in ops)
    lam,V,j0,ma0,e0,samples=span_support(t,ops,avg)
    k=V.shape[1];raw0=k+t.K*ma0.sum()
    D,chosen,record=pool_search(t,ops,avg,samples)
    tr,j1,ma1,e1=verifyD(ops,D)
    raw1=tr+t.K*ma1.sum()
    U=min(raw0,raw1);kind='cut' if raw0<=raw1 else 'mix'
    nums=dict(cut=ma0,mix=ma1);pick=dict(cut=j0,mix=j1)
    parent=''
    if tag=='flat_S':
        for label in ('dual','flex'):
            qfile=P/'modal/data'/('S1_'+label+'.npz')
            tr2,j2,ma2,e2=verifyD(ops,np.load(qfile)['D'])
            u=tr2+t.K*ma2.sum()
            if u<U:U=u;kind=label
            nums[label]=ma2;pick[label]=j2
            if label=='dual':parent=u
    chosen_info=inspect(stack(ops,chosen))
    random=np.random.default_rng(938277).integers(t.count,size=chosen.shape)
    random_info=inspect(stack(ops,random))
    parent_plan=''
    refs={}
    if tag in ('flat_S','roof_T'):
        p=inspect(shot(ops))
        parent_plan=p[0]
        refs={'parent_sv':p[3],'parent_odd':p[4]}
    alln=int((lam>=1).sum())
    low=max(chosen_info[0],random_info[0],alln,parent_plan or 0)
    cap=int(np.floor(U+1.e-5));assert low<=cap and record[:,1].max()<=U+1.e-5,(tag,cap,low,record[:,1].max())
    ii=pick[kind];mm=nums[kind]
    row=dict(tag=tag,m=t.m,a=t.a,nload=t.L,shape=t.shape,tones=' '.join(map(str,t.fs)),background=t.bg,
             K=t.K,actions=t.count*len(t.fs),random20=random_info[0],design20=chosen_info[0],
             odd20=chosen_info[1],odd20_max=chosen_info[2],uniform=alln,parent=parent_plan,lower=low,
             upper=cap,gap=cap-low,best=kind,raw=U,projector=raw0,k=k,mix=raw1,trace_mix=tr,
             legacy=parent,relaxed_primal=record[:,1].max(),max_check=max(e0,e1),
             orth=d.rel(V.T@V,np.eye(k)),**d.runtime(start))
    # Preserve spectra and the actual schedules. Recompute D from 'extremes' by replaying the recorded updates.
    np.savez_compressed(OUT/('proof_'+tag+'.npz'),max_ids=ii,maxima=mm,uniform_eig=lam,
         cut_ids=j0,cut_max=ma0,mix_ids=j1,mix_max=ma1,extremes=chosen,random=random,history=record,
         design_sv=chosen_info[3],design_odd=chosen_info[4],random_sv=random_info[3],
         random_odd=random_info[4],**refs)
    faces=[dict(tag=tag,f=op.f,method=kind,code=int(j),load_index=''.join(map(str,op.codes[j])),
                tail=val,contrib=t.K*val,active=' '.join(map(str,op.act)),passive=' '.join(map(str,op.hid)))
           for op,j,val in zip(ops,ii,mm)]
    print(tag,'L/U',low,cap,'R/20/odd',random_info[:2],chosen_info[:2],'cut/mix',round(raw0,4),round(raw1,4),'sec',round(row['sec'],2),flush=True)
    return row,faces
def run():
    rows=[];faces=[]
    for t in grid():
        for arm in 'ST':
            r,u=contract(t,arm)
            rows.append(r);faces.extend(u)
            d.table(OUT/'intervals.csv',rows);d.table(OUT/'maxima.csv',faces)
if __name__=='__main__':run()
