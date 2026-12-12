"""Independent active and hidden finite differences at the two material anchors."""
from tangent import *

def run():
    start=now()
    truth=parents()
    rng=np.random.default_rng(621204)
    directions={n:rng.standard_normal((6,n**3)) for n in [5,6]}
    rows=[]
    for name in NAMES:
        d=D[name]
        for n in (5,6):
            m=fixture(name,n)
            for i,obj in enumerate(CASES):
                x=project(truth['fine'][i]) if n==5 else truth['truth'][i].ravel()
                a,h=deriv(m,d,x)
                v=directions[n][i]
                v=v/la.norm(v)
                u=v*.10*np.sqrt(len(x))
                step=1.e-4
                plus=evaluate(m,d,x+step*u)
                minus=evaluate(m,d,x-step*u)
                diff=[e.real(s-t)/(2*step*SIG) for s,t in zip(plus,minus)]
                rows.append(dict(arm=name,object=obj,n=n,A_rel=rel(a@v,diff[0]),H_rel=rel(h@v,diff[1])))
    tab('derivative_test.csv',rows)
    worst=max(max(r['A_rel'],r['H_rel']) for r in rows)
    assert worst<3.e-6
    receipt('derivative',start,max_relative=worst)
if __name__=='__main__':run()
