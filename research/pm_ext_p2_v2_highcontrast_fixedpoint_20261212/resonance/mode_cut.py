"""Sharp PEC modal cutoff where a specified ambiguous pair first changes a material entry."""
from invisible import *
from math import erfc
def lower(axis,N,j,k,L0,rec):
    # Bound the unscaled first missing cosine moment. The cell sinc is positive.
    g=[[0,5,12,13,14],[2],[4],[8],[15]] if axis=='x' else [[0,5],[3],[4],[8]]
    guess=json.loads(rec['guess'])
    h=N//2
    x=[F(1)]*h
    for indices,y in zip(g,guess):
        for p in indices:x[p]=F(str(y))
    assert F(str(rec['radius']))<F(1,10**6)
    val=sum((SIGN[l]*x[l]*cosine(k*(F(1,2)+F(7,10)/L0*(F(2*l+1,2*N)-F(1,2))))
             for l in range(h)),F(0))/h
    assert val-EPS-F(2,10**6)>F(1,10)
    return float(val)
def modepair():
    Lz=F(47,50)
    def s(i,j):return (i*i+(j/Lz)**2)
    low,i,j=min((max(s(i,j),s(11-i,9-j)),i,j) for i in range(12) for j in range(10))
    assert (i,j)==(5,5)
    return low,np.array([[6,0,4],[5,0,5]])
def tables(w,Lj,k):
    n=len(w)
    i=np.arange(2*k+1)
    theta=.5+BOX*((np.arange(n)+.5)/n-.5)/Lj
    return np.cos(np.outer(i*np.pi,theta))@w*(np.sinc(i*BOX/(2*Lj*n))/n)
def integrate(arrays,idx,pol):
    # Independent separable product of exact sin-sin and cos-cos integrals.
    p=np.zeros((len(idx),len(idx)))
    for c in range(3):
        m=np.outer(pol[:,c],pol[:,c])*BOX**3
        for j,w in enumerate(arrays):
            v=idx[:,j]
            t=tables(w,L[j],int(v.max()))
            m*=.5*(t[abs(v[:,None]-v)]+(1 if c==j else -1)*t[v[:,None]+v])
        p+=m
    return p
def both(u,v,extend=False):
    lam,idx,pol=catalog(44)
    if extend:
        extra=modepair()[1]
        idx=np.vstack([idx,extra])
        lam=np.r_[lam,(norm(extra/L,axis=1)*1.5)**2]
        pol=np.vstack((pol,[[0.,2/np.sqrt(np.prod(L)),0.]]*2))
    w=np.array([0.,1.,1.,0.])
    V=5.5*integrate((abs(u),w,abs(v)),idx,pol)
    D=5.5*integrate((u,w,v),idx,pol)
    return lam,V+D,V-D
def signal(lam,v,ports,f):
    r=len(ports)
    P=np.eye(len(lam))[:,ports]
    a=np.diag(lam/(f*f)-1-1j/Q)-(1+.006j/f)*v-1j*H0*(P@P.T)
    u=solve(a,P)
    assert norm(a@u-P,axis=0).max()<1.e-10
    return S0*np.eye(r)+GAIN*P.T@u
def main():
    if not __debug__:raise RuntimeError('Do not disable verification')
    u,dx=proof('x',32,10,F(1),[0,5,12,13,14],[2,4,8,15])
    v,dz=proof('z',24,8,F(47,50),[0,5],[3,4,8])
    a=lower('x',32,0,11,F(1),dx);b=lower('z',24,2,9,F(47,50),dz)
    low,pair=modepair()
    print('threshold GHz',1.5*np.sqrt(float(low)),'unscaled moments',a,b)
    lam,V,W=both(u,v,True)
    ref=11*BOX**3/(2*np.prod(L))*tables(u,L[0],6)[11]*tables(v,L[2],5)[9]
    E=V-W
    assert abs(E[-1,-2]-ref)<1.e-12
    E[-1,-2]=E[-2,-1]=0.
    assert norm(E)<1.e-12 and norm(V-W)>.05
    print('new entry',ref,'remainder',norm(E))
    cases=[('114 old 16',114,np.arange(16)),('116 old 16',116,np.arange(16)),
           ('116 plus 2',116,np.r_[np.arange(16),114,115]),('116 complete',116,np.arange(116))]
    rows=[]
    for name,k,ports in cases:
        for label,frequencies in [('six',FREQ[:-1]),('out',FREQ[-1:]),('threshold',[1.5*np.sqrt(float(low))])]:
            e=np.stack([signal(lam[:k],V[:k,:k],ports,f)-signal(lam[:k],W[:k,:k],ports,f) for f in frequencies])
            snr=norm(e)/NOISE
            rows.append(dict(system=name,band=label,delta=norm(e),delta_over_sigma=snr,
                bayes_error=.5*erfc(snr/2),changed_entry=ref,min_cutoff=1.5*np.sqrt(float(low))))
            print(name,label,'delta/sigma %.7g, error %.5g'%(snr,rows[-1]['bayes_error']))
    save_csv(OUT/'cutoff.csv',rows)
if __name__=='__main__':main()

