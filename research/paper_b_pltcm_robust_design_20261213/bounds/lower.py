"""Exact lower witness for all 16 equally weighted binary settings of the tilted 8-strip hardware.
The upper and lower witnesses use identical finite-coefficient conventions.
"""
from continuum import *
def sylvester(C):
    # Bareiss elimination on integer matrices, without pivoting; pivots are leading principal minors.
    assert np.array_equal(C,C.T)
    B=C.copy();prev=1;bits=[]
    while len(B):
        p=B[0,0]
        assert type(p) is int and p>0
        bits.append(p.bit_length())
        if len(B)==1:break
        B=(B[1:,1:]*p-B[1:,0,None]*B[0,None,1:])
        assert np.all(B%prev==0)
        B=B//prev
        prev=p
    return bits
def lower(op,U):
    sz,(mr,mi,dr,di)=exact_corners(op)
    se=den(op.e.real,op.e.imag);su=den(U)
    un=scaled(U,su)
    e=op.e.reshape(N**3,3,8);a=scaled(e.real,se);b=scaled(e.imag,se)
    def cross(x,y):return (x[:,:,op.r]*y[:,:,op.s]).sum(1).T
    wr=(cross(a,a)-cross(b,b))@un
    wi=(cross(a,b)+cross(b,a))@un
    p,q=op.q.imag.as_integer_ratio()
    alpha=Fraction((p*100*250)**2*N**3*sz**4,q*q*(se**2*su)**2)
    H=2**40
    m=len(U.T)
    assert op.t.K==80
    C=(-H*(un.T@un))//(su**2)
    for j in (2*bits)@np.array([27,9,3,1]):
        yr=mr[j]@wr-mi[j]@wi
        yi=mr[j]@wi+mi[j]@wr
        Gram=yr.T@yr+yi.T@yi
        c=5*H*alpha.numerator
        d0=alpha.denominator*(dr[j]**2+di[j]**2)
        assert type(c) is int and type(d0) is int
        C+=(c*Gram)//d0
    C-=17*m*np.eye(m,dtype=int).astype(object)
    return C,sylvester(C)
def run():
    st=d.clock()
    op=State(Trial('binary',m=8,L=2,fs=(3.15,)),'T',3.15)
    A=stack([op],np.arange(16)[None]);_,s,vt=la.svd(A,full_matrices=False)
    m=int(sum(s>1));U=vt[:m].T.copy()
    C,minorbits=lower(op,U)
    f=np.array(C,dtype=float)/2**40
    err=la.norm(f-((A@U).T@(A@U)-U.T@U))
    assert err<1.e-6
    np.savez_compressed(OUT/'binary_lower.npz',U=U,
         C=np.array([str(v) for v in C.ravel()]).reshape(C.shape),s=s)
    row=dict(certified=m,prior=s[m-1],next=s[m],difference=err,
             min_eig_indicator=la.eigvalsh(f)[0],minor_bits=minorbits,**d.runtime(st))
    d.dump(OUT/'binary_lower.json',row);print(row)
if __name__=='__main__':run()
