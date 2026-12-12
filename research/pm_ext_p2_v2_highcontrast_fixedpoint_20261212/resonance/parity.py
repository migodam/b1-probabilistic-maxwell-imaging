"""Exact cutoff enumeration and independent parity-block experiment. No archive needed."""
from mode_cut import *
def catalog_exact(maxcut):
    out=[]
    for a in product(range(9),repeat=3):
        if sum(i>0 for i in a)<2:continue
        d=sum((i*q)**2 for i,q in zip(a,(1,F(25,27),F(50,47))))
        if d<=maxcut:out.append((d,a))
    return sorted(out)
def generate(s):
    transverse=[];grad=[]
    for d,p in s:
        xyz=np.array(p)
        u=xyz/L;u/=norm(u)
        if np.all(xyz):
            v=np.cross(u,[1.,0.,0.]);v/=norm(v)
            pol=[v,np.cross(u,v)]
            grad.append((0.,xyz,u))
        else:pol=[(xyz==0).astype(float)]
        for b in pol:transverse.append((2.25*float(d),xyz,b))
    m=transverse+grad
    lam=np.array([d for d,_,_ in m])
    idx=np.stack([p for _,p,_ in m])
    pol=np.stack([b*np.sqrt(np.prod(np.where(p==0,1.,2.)/L)) for _,p,b in m])
    old=catalog(44)
    assert np.array_equal(idx[:16],old[1][:16]) and norm(pol[:16]-old[2][:16])<1.e-12
    return lam,idx,pol
def main():
    if not __debug__:raise RuntimeError('Do not disable verification')
    k0=modepair()[0]
    k1=k0+F(25,27)**2
    assert 9**2*F(25,27)**2>k1
    spectrum=catalog_exact(k1)
    pairs=[]
    for (d,p),(e,q) in __import__('itertools').combinations(spectrum,2):
        i,j,k=[a+b for a,b in zip(p,q)]
        if i>=11 and k>=9 and i%2 and k%2 and not j%2:pairs.append((p,q,e))
    assert pairs==[((5,0,5),(6,0,4),k0),((5,1,5),(6,1,4),k1)]
    u,_=proof('x',32,10,F(1),[0,5,12,13,14],[2,4,8,15])
    v,_=proof('z',24,8,F(47,50),[0,5],[3,4,8])
    w=np.array([0.,1.,1.,0.])
    out=[]
    for cutoff in [k0,k1]:
        lam,idx,pol=generate([(d,p) for d,p in spectrum if d<=cutoff])
        parity=(idx%2)@np.array([4,2,1])
        assert not np.any(parity[:16]==0)
        for sector in [[0,5],[2,7]]:
            # Only these two invariant pairs can contribute to the difference.
            keep=np.flatnonzero(np.isin(parity,sector))
            codes=parity[keep]
            V=5.5*integrate((abs(u),w,abs(v)),idx[keep],pol[keep])
            D=5.5*integrate((u,w,v),idx[keep],pol[keep])
            diff=codes[:,None]!=codes
            assert norm(V[diff])+norm(D[~diff])<1e-11
            Z=V+D
            U=np.where(codes==sector[0],-1.,1.)
            assert norm((V-D)-U[:,None]*Z*U)<1e-11
            if sector[0]==2 and cutoff==k0:assert norm(D)<1.e-11
            for add in ([False,True] if sector[0]==0 else [False]):
                ports=np.flatnonzero(keep<16)
                if add:
                    extra=np.flatnonzero(np.all(idx[keep]==[6,0,4],axis=1))
                    assert len(extra)==1
                    ports=np.r_[ports,extra]
                for band,freq in [('train',FREQ[:6]),('H2',FREQ[-1:]),('at_cut',[np.sqrt(float(cutoff))*1.5])]:
                    above=[]
                    for f in freq:
                        # Both solves include the active load, and are checked separately.
                        S=signal(lam[keep],V+D,ports,f);T=signal(lam[keep],V-D,ports,f)
                        assert norm(S-U[ports,None]*T*U[ports])<1.e-10
                        above.append(S-T)
                    d=norm(np.stack(above))/NOISE
                    out.append(dict(cut_GHz=np.sqrt(float(cutoff))*1.5,dimension=len(lam),
                         sector='_'.join(map(str,sector)),block=len(keep),extra_604=int(add),band=band,
                         delta_V=2*norm(D),delta_sigma=d,probability=.5*erfc(d*.5)))
                    print(len(lam),sector,add,band,f'{d:.6g}')
    save_csv(OUT/'parity.csv',out)
if __name__=='__main__':main()

