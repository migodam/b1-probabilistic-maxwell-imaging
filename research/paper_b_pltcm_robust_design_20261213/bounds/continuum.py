"""Four independent continuous reactive terminations.
Treat the archived binary64 field and impedance arrays as exact coefficients.
Select a witness in floating point; certify the bound using Gaussian integers.
"""
from certify import *
from functools import lru_cache
from math import comb
from fractions import Fraction
bits=np.indices((2,)*4).reshape(4,-1).T
digits=np.indices((3,)*4).reshape(4,-1).T
ai,bi=np.indices((16,16)).reshape(2,-1)
p3=(bits[ai]+bits[bi])@np.array([27,9,3,1])
p5=(digits[:,None]+digits[None,:])@np.array([125,25,5,1])
def mixpoly(op,u,v,det_r,det_i):
    # Coefficients in t^i (1-t)^(2-i). No binomial included in basis.
    def prod(a,b):
        out=np.zeros((81,len(op.i),len(op.r)),dtype=a.dtype)
        x=a[ai[:,None,None],op.r[None,None,:],op.i[None,:,None]]
        y=b[bi[:,None,None],op.s[None,None,:],op.j[None,:,None]]
        block=x*y
        x=a[ai[:,None,None],op.s[op.nz][None,None,:],op.i[None,:,None]]
        y=b[bi[:,None,None],op.r[op.nz][None,None,:],op.j[None,:,None]]
        block[:,:,op.nz]+=x*y
        np.add.at(out,p3,block)
        return out
    mr=prod(u,u)-prod(v,v)
    mi=prod(u,v)+prod(v,u)
    dr=np.zeros(81,dtype=u.dtype)
    di=np.zeros(81,dtype=u.dtype)
    np.add.at(dr,p3,det_r[ai]*det_r[bi]-det_i[ai]*det_i[bi])
    np.add.at(di,p3,det_r[ai]*det_i[bi]+det_i[ai]*det_r[bi])
    return mr,mi,dr,di
def poly2(mr,mi,dr,di,wr,wi):
    # Sum of squared modulus coefficients of the numerator and denominator.
    kr=wr@wr.T+wi@wi.T
    ki=wi@wr.T-wr@wi.T
    def vec(a):return a.reshape(81,-1)
    g=vec(mr@kr-mi@ki)@vec(mr).T+vec(mr@ki+mi@kr)@vec(mi).T
    d=dr[:,None]*dr[None,:]+di[:,None]*di[None,:]
    def coalesce(c):
        out=np.zeros(625,dtype=c.dtype)
        np.add.at(out,p5.ravel(),c.ravel())
        return out.reshape((5,)*4)
    return coalesce(g),coalesce(d)
# Integer-valued dyadic half-subdivision. Each child is scaled by an irrelevant positive factor 16.
left=np.array([[comb(4-i,j-i)*2**(4-j) if j>=i else 0 for i in range(5)] for j in range(5)],dtype=object)
right=np.array([[comb(i,j)*2**j if j<=i else 0 for i in range(5)] for j in range(5)],dtype=object)
corners=(slice(None,None,4),)*4
def cover(g,depth=0,budget=200000):
    if np.all(g>0):return True,1,depth
    if np.any(g[corners]<=0) or depth>=72 or budget<=0:return False,1,depth
    size=0;maxd=depth
    a=g.reshape(5,-1)
    for split in (left,right):
        child=split@a if g.dtype==object else split.astype(float)@a
        ok,n,k=cover(child.reshape(g.shape).transpose(1,2,3,0),depth+1,budget-size-1)
        size+=n;maxd=max(maxd,k)
        if not ok:return False,size,maxd
    return True,size,maxd
def choose(op):
    avg=op.average()
    lam,V=eig(avg);r=int((lam>=1).sum())
    lo=max(r-2,0);hi=r+36
    k=np.arange(lo,hi+1)
    tails=op.tails(V,lo,hi)
    raw=k+80*tails.max(0)
    order=np.argsort(raw)
    # Exact continuum proof below. This auxiliary 7^4 grid is not an upper bound.
    return V[:,:k[order[0]]],r,raw[order[0]]
def floatpoly(op,V):
    a=op.system(op.x[[0,-1]][bits])
    det=np.linalg.det(a)
    u=2*np.sqrt(50)*np.linalg.solve(a,op.P)*det[:,None,None]
    w=op.W-op.W@V@V.T
    return poly2(*mixpoly(op,u.real,u.imag,det.real,det.imag),w.real,w.imag)
def den(*arr):
    return max(float(q).as_integer_ratio()[1] for a in arr for q in np.asarray(a).ravel())
def scaled(a,s):
    def at(x):
        n,b=float(x).as_integer_ratio()
        assert s%b==0
        return n*(s//b)
    return np.array([at(x) for x in np.asarray(a).ravel()],dtype=object).reshape(np.shape(a))
def det2(a,b):
    """Leibniz expansion over column subsets, both arrays of Python integers."""
    n=len(a)
    @lru_cache(None)
    def acc(mask):
        if mask==0:return (1,0)
        i=n-mask.bit_count();r=z=0;sg=1
        tmp=mask
        while tmp:
            j=(tmp&-tmp).bit_length()-1
            x,y=acc(mask^(1<<j));u,v=a[i,j],b[i,j]
            r+=sg*(u*x-v*y);z+=sg*(u*y+v*x)
            tmp^=1<<j;sg=-sg
        return r,z
    v=acc((1<<n)-1)
    acc.cache_clear()
    return v
def exact_corners(op):
    t=h.tune(op.f)
    s=50*den(op.z.real,op.z.imag,t.real,t.imag,op.x[[0,-1]],1.5)
    ar=scaled(op.z.real,s);bi=scaled(op.z.imag,s)
    assert type(ar[0,0]) is int
    ar[op.act,op.act]+=50*s+scaled(t.real,s).item()
    bi[op.act,op.act]+=scaled(t.imag,s).item()
    u=np.zeros((16,8,4),dtype=object);v=np.zeros_like(u)
    er=np.zeros(16,dtype=object);ei=np.zeros(16,dtype=object)
    for i,x in enumerate(op.x[[0,-1]][bits]):
        a=ar.copy();b=bi.copy()
        a[op.hid,op.hid]+=3*s//2+scaled(x,s//50)
        b[op.hid,op.hid]+=scaled(x,s)
        er[i],ei[i]=det2(a,b)
        for j,t in enumerate(op.act.tolist()):
            for p in range(8):
                sl=np.ix_(np.arange(8)!=t,np.arange(8)!=p)
                q,r=det2(a[sl],b[sl])
                u[i,p,j]=(-1)**(t+p)*q
                v[i,p,j]=(-1)**(t+p)*r
        assert np.array_equal(a@u[i]-b@v[i],op.P.astype(int).astype(object)*er[i])
        assert np.array_equal(a@v[i]+b@u[i],op.P.astype(int).astype(object)*ei[i])
    return s,mixpoly(op,u,v,er,ei)
def exact_fields(op,V):
    e=op.e.reshape(-1,3,8)
    se=den(e.real,e.imag);su=den(V)
    u=scaled(V,su)
    a=scaled(e.real,se);b=scaled(e.imag,se)
    def wp(f,g):return (f[:,:,op.r]*g[:,:,op.s]).sum(1).T
    wr=wp(a,a)-wp(b,b);wi=wp(a,b)+wp(b,a)
    def project(w):return (su*su)*w-(w@u)@u.T
    return se**2*su**2,project(wr),project(wi)
def exactpoly(op,V):
    sz,mix=exact_corners(op)
    sw,wr,wi=exact_fields(op,V)
    n,denom=poly2(*mix,wr,wi)
    assert op.q.real==0 and N==8 and SIG==.0004
    p,q=op.q.imag.as_integer_ratio()
    # |q/2 * (2 sqrt(50))^2 * 0.1 sqrt(512)/0.0004|^2.
    alpha=Fraction((p*100*250)**2*N**3*sz**4,q*q*sw**2)
    return n*alpha.numerator,denom*alpha.denominator
def evalpoly(num,denom,x):
    def at(a):
        for z in x:a=np.array([z**i*(1-z)**(4-i) for i in range(5)])@a.reshape(5,-1)
        return float(a[0])
    # Use normalized coefficients for this floating-point check only.
    return at(num)/at(denom)
def verify(op,V,n,d0,expected):
    # Check for implementation errors independently of the sign proof.
    n0,d1=floatpoly(op,V)
    scale=max(d0.ravel())
    norm=lambda z: np.array([x/scale for x in z.ravel()]).reshape(z.shape)
    n1,d2=norm(n),norm(d0)
    rng=np.random.default_rng(915252)
    errors=[]
    for u in np.vstack([bits,rng.random((48,4))]):
        x=op.x[0]+(op.x[-1]-op.x[0])*u
        M=op.system(x[None]);I=2*np.sqrt(50)*np.linalg.solve(M,op.P)
        A=op.mixer(I)[0]@op.W
        y=la.norm(A-A@V@V.T)**2
        errors.extend([abs(y-evalpoly(n0,d1,u)),abs(y-evalpoly(n1,d2,u))])
    assert max(errors)<1.e-6
    # (raw - k) is a rational number of units over 1000.
    k=V.shape[1]
    ok,leaves,depth=cover((expected-1000*k)*d0-80000*n)
    assert ok
    return leaves,depth,max(errors)
def save_constants():
    op=State(Trial('grid',m=8,L=7,fs=(3.15,)),'S',3.15)
    t=h.tune(op.f)
    def record(x):return dict(decimal=float(x),binary64=float(x).hex())
    d.dump(OUT/'continuous_contract.json',
           dict(arms=['S','T'],frequencies_GHz=[3.15],dwell=80,material_voxels=512,
                source_amplitude='unit power wave per driven port',channels='reciprocal upper triangle',
                sigma_each_real_axis='1/2500',rms_contrast='1/10',
                original_strip_indices=[0,1,4,5,7,8,9,10],local_drives=op.act,local_passive=op.hid,
                reference_ohm=50,active_series_real=record(t.real),active_series_imag=record(t.imag),
                independent_passive_law='3/2 + X/50 + jX',minimum_X=record(op.x[0]),
                maximum_X=record(op.x[-1]),q_imag=record(op.q.imag)))
def run():
    save_constants()
    rows=[]
    for arm in 'ST':
        st=d.clock()
        op=State(Trial('grid',m=8,L=7,fs=(3.15,)),arm,3.15)
        V,r,grid_score=choose(op);k=V.shape[1]
        n0,d1=floatpoly(op,V)
        hi=int(np.ceil(grid_score))
        while not cover((hi-k-.001)*d1-80*n0)[0]:hi+=1
        print(arm,'grid',k,r,grid_score,hi,flush=True)
        n,d0=exactpoly(op,V)
        # Save the unnormalized integer coefficients for cheap independent replay.
        milli=1000*hi-1
        while not cover((milli-1000*k)*d0-80000*n)[0]:milli+=1000
        leaves,depth,err=verify(op,V,n,d0,milli)
        np.savez_compressed(OUT/('continuous_'+arm+'.npz'),U=V,
             N=np.array([str(x) for x in n.ravel()]),D=np.array([str(x) for x in d0.ravel()]),
             milli=milli)
        row=dict(arm=arm,k=k,uniform_grid=r,grid_min=grid_score,
                 ceil_strict=milli/1000,cap=milli//1000,leaves=leaves,max_depth=depth,max_check=err,**d.runtime(st))
        rows.append(row);print(row,flush=True)
        d.table(OUT/'continuous.csv',rows)
if __name__=='__main__':run()
