"""Exact rational certificate for the stored, symmetrized 26 x 26 section.
No eigensolver or interval library. Works from just evidence/moments.npz.
The file is *not* produced by any inverse routine.
"""
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import csv,sys
import numpy as np
D=Path(__file__).resolve().parent
E=D/'evidence'
def strictly_positive(a):
    """All leading minors are positive, by integer fraction-free elimination."""
    n=len(a)
    scale=lcm(*(v.denominator for row in a for v in row))
    x=[[int(v*scale) for v in row] for row in a]
    old=1
    for i in range(n):
        pivot=x[i][i]
        assert pivot>0
        for j in range(i+1,n):
            for k in range(i+1,n):
                x[j][k],rem=divmod(x[j][k]*pivot-x[j][i]*x[i][k],old)
                assert rem==0
        old=pivot
    return n
def build():
    from model import BASE,basis
    v={f.stem:np.load(f)['mat'] for f in sorted((BASE/'24/vault').glob('*.npz'))}
    assert len(v)==9
    v['lambda16']=basis(2)[1][16]
    np.savez_compressed(E/'moments.npz',**v)
def main():
    if '--build' in sys.argv:build()
    assert __debug__
    src=np.load(E/'moments.npz')
    n=26;q=500;u=F('0.1')
    lo,hi=F('3.78970'),F('3.79044')
    f2=F(9,4)*(1+F(25,27)**2+F(100,47)**2)
    for lam in [f2,F(float(src['lambda16']))]:
        assert all(abs(lam/f**2-1)*q<=u for f in [lo,hi])
    eps=F('0.0016')
    assert F('.006')/lo<=eps
    target=F('1.01')
    energy=n*(target+eps)
    assert F('5.10')**2>=n
    breaks=[('0','4.5','.0544'),('4.5','5.5','.0498'),('5.5','5.75','.0487'),('5.75','6','.04784')]
    rows=[]
    for key in sorted(src.files):
        if key=='lambda16':continue
        a=src[key]
        v=[[(F(float(c))+F(float(d)))/2 for c,d in zip(a[i],a[:,i])] for i in range(n)]
        assert strictly_positive(v)==n
        e=[F(int(i==16)) for i in range(n)]
        for l,h,w in breaks:
            low,high,wmin=F(l),F(h),F(w)
            mat=[[high*v[i][j]+int(i==j) for j in range(n)]+[e[i]] for i in range(n)]
            mat.append(e+[1-high*wmin])
            assert strictly_positive(mat)==n+1
            # All beta in [low,high], all f in [lo,hi] and all allowed feedback matrices.
            a0=q*wmin/(1+u*u)
            if a0>energy:
                rule='trace';surplus=a0-energy
            else:
                assert low>0
                ms=q*(energy-a0)/low
                sq=F('5.10')+u*energy
                unused=(a0-eps)**2-n*target**2-sq**2-ms
                # Compare the two sides after moving 2*sq*sqrt(ms) to the right.
                assert unused>0 and unused**2>4*sq**2*ms
                rule='trace+square'
                surplus=unused**2-4*sq**2*ms
            rows.append(dict(case=key,beta_min=l,beta_max=h,weight_min=w,
                freq_min=str(float(lo)),freq_max=str(float(hi)),floor='1.01',
                proof=rule,positive_integer_margin=surplus.numerator,denominator=surplus.denominator))
    assert len(rows)==36
    with (E/'exact_floor.csv').open('w',newline='') as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0]));z.writeheader();z.writerows(rows)
    print('Exact arithmetic, 9 x 4 panels. rho > 1.01 throughout 3.78970--3.79044 GHz and 0 <= beta <= 6.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O for arithmetic certificates')
    main()
