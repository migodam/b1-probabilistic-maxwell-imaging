"""Two disjoint high-contrast materials, same 24/32/continuous PEC-114 moment matrices.
The maximum field indices follow the modal catalog. The sign design and the rational
verification of a nearby exact solution are independent of the stored observations.
"""
from fractions import Fraction as F
from math import factorial
from moments import *
OUT=HERE/'evidence'
OUT.mkdir(exist_ok=True)
SIGN=[1,-1,-1,1,1,1,-1,-1,-1,1,1,1,-1,-1,-1,-1]
def atan(q,n):
    return sum(F((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(n))
pi=F('3.14159265358979323846')
assert pi<16*atan(5,22)-4*atan(239,7)<16*atan(5,23)-4*atan(239,6)<pi+F(1,10**20)
EPS=F(1,10**18)
def cosine(t):
    x=((t+1)%2-1)*pi
    y=sum((-1)**l*x**(2*l)/factorial(2*l) for l in range(21))
    err=F(1,10**20)+abs(x)**42/factorial(42)
    # Round the rational Taylor value. This denominator keeps later products small.
    r=F(round(y*10**20),10**20)
    assert abs(y-r)+err<EPS
    return r
def mat_norm(a):
    return max(sum(abs(v) for v in row) for row in a)
def proof(axis,N,b,L0,equal,free):
    h=N//2
    m=b//2
    assert len(free)==m-1
    group=[equal]+[[i] for i in free]
    group.append(sorted(set(range(h))-set(equal+free)))
    assert sorted(sum(group,[]))==list(range(h))
    c=np.array([[SIGN[j]*cosine(k*(F(1,2)+F(7,10)/L0*(F(2*j+1,2*N)-F(1,2))))
               for j in range(h)] for k in range(1,b,2)],dtype=object)
    a=np.column_stack([c[:,u].sum(axis=1) for u in group])
    D=a[:,:-1];f=a[:,-1]
    def quant(x):
        return np.vectorize(lambda y:F(round(y*10**10),10**10),otypes=[object])(x)
    B=quant(np.linalg.inv(D.astype(float)))
    guess=quant(np.linalg.solve(D.astype(float),-f.astype(float)))
    delta=mat_norm(np.eye(m,dtype=int)-B@D)+mat_norm(B)*h*EPS
    res=max(abs(B@(D@guess+f)))+mat_norm(B)*h*EPS*max(F(1),max(abs(guess)))
    assert delta<F(1,2)
    radius=res/(1-delta)
    bound=F('.644') if axis=='x' else F('.763')
    assert radius<F(1,10**6) and min(guess)-radius>bound and max(guess)+radius<1
    # Use ordinary floating point at full accuracy for an independent wave replay.
    freq=np.arange(1,b,2)
    C=np.cos(np.outer(freq*np.pi,.5+(.7/float(L0))*((np.arange(h)+.5)/N-.5)))*SIGN[:h]
    A=np.column_stack([C[:,u].sum(axis=1) for u in group])
    x=np.linalg.solve(A[:,:-1],-A[:,-1])
    p=np.ones(h)
    for row,value in zip(group,x):p[row]=value
    p*=SIGN[:h]
    ans=np.r_[p,-p[::-1]]
    rec=dict(axis=axis,N=N,max_order=b,min_entry=float(min(abs(ans))),
       lower_cert=float(bound),delta=float(delta),residual=float(res),radius=float(radius),
       guess=json.dumps(guess.astype(float).tolist()),profile=json.dumps(ans.tolist()))
    return ans,rec
def down(a,n):
    m=len(a)
    i=((2*np.arange(n*4)+1)*m)//(8*n)
    return a[i].reshape(n,4).mean(1)
def averaged(u,v,n,sign):
    # The identity [ab]_+ = (|a||b|+ab)/2 avoids rasterizing a fine 3D grid.
    mat=(np.outer(down(abs(u),n),down(abs(v),n))+sign*np.outer(down(u,n),down(v,n)))*5.5
    box=(abs(np.arange(n)+.5-n/2)<n/4)
    return np.maximum(mat[:,None,:]*box[None,:,None],0.)
def main():
    if not __debug__:raise RuntimeError('Do not disable verification')
    u,dx=proof('x',32,10,F(1),[0,5,12,13,14],[2,4,8,15])
    v,dz=proof('z',24,8,F(47,50),[0,5],[3,4,8])
    assert F('.644')*F('.763')*11>5
    print('nonzero real contrast',11*min(abs(u))*min(abs(v)),11)
    save_csv(OUT/'null_certificate.csv',[dx,dz])
    results=[]
    for K in (26,70,114):
        op=Cosine(K)
        assert op.shape[0]<=11 and op.shape[2]<=9
        for n in (24,32,96):
            a,b=[averaged(u,v,n,s) for s in [1,-1]]
            rule='point' if n!=96 else 'exact'
            if n==96:assert not np.any(a*b) and abs(norm(a)/norm(b)-1)<1.e-12
            V,W=[op.material(m.ravel(),n,rule) for m in (a,b)]
            S,H,cert=measure(FREQ,op.lam,V)
            T,J,_=measure(FREQ,op.lam,W)
            S0_,H0_,_=measure(FREQ,op.lam,V*0)
            pair=norm(a-b)/(norm(a)+norm(b))
            r=dict(modes=K,grid=n,rule=rule,contrast_floor=11*min(abs(u))*min(abs(v)),
                  joint_lower=pair,V_relative=norm(V-W)/norm(V),
                  S_relative=norm(S-T)/norm(S-S0_),H_relative=norm(H-J)/norm(H-H0_))
            print(K,n,*(f'{z:.5g}' for z in list(r.values())[4:]))
            assert pair>.5 and max(r['V_relative'],r['S_relative'],r['H_relative'])<1.e-10
            results.append(r)
            del a,b
    save_csv(OUT/'null_replay.csv',results)
if __name__=='__main__':main()

