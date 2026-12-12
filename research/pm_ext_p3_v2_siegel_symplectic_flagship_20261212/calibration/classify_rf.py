"""Offline strict/tied/non-tight classification without a numerical SDP oracle."""
from common_rf import *
from bm import F,verify_grounded
from score_rf import exact_scores
from fractions import Fraction
from collections import Counter


def integer_direction(C,s,z):
    """A=signed energy, B=absolute energy, m=max squared integer coordinate."""
    i,j=np.nonzero(np.triu(C,1))
    values=[float(x).as_integer_ratio() for x in C[i,j]]
    den=max(k for _,k in values)
    terms=[a*(den//k)*int(s[u])*int(s[v])*(int(z[u])-int(z[v]))**2
           for (a,k),u,v in zip(values,i,j)]
    return sum(terms),sum(map(abs,terms)),den,max(int(x)**2 for x in z)


def classify(C,s,cert):
    assert exact_scores(C,{'test':s})[0]['test']==1
    w=C*s[:,None]*s
    margin=verify_grounded(C,s,cert)
    ans=dict(strict_margin=margin,status='unknown',energy_num='',abs_num='',denominator='',
             max_squared='',proof_lower_num=0,proof_lower_den=1)
    if margin>0:
        ans['status']='strict'
    elif np.min(w)>=0:
        # Every edge attains its own upper bound. Count connected components.
        edges=w>0
        left=set(range(len(w)));parts=0
        while left:
            parts+=1;stack=[left.pop()]
            while stack:
                u=stack.pop()
                add=left.intersection(np.flatnonzero(edges[u]))
                left-=add;stack.extend(add)
        ans['status']='tied' if parts>1 else 'strict'
    else:
        H=np.diag(w.sum(1))-w
        _,Q=np.linalg.eigh(H)
        z=np.rint(Q[:,0]*F).astype(np.int64)
        a,b,d,m=integer_direction(C,s,z)
        if a<0:
            # For T=-A/(4 m B), take the rank-two rows
            # s_i * (1-T z_i², 2 sqrt(T) z_i)/(1+T z_i²).
            # The gain is bounded below by -4T(A+2TmB)=A²/(2mB).
            lower=Fraction(a*a,2*m*b*d)
            ans.update(status='nontight',energy_num=a,abs_num=b,denominator=d,max_squared=m,
                       proof_lower_num=lower.numerator,proof_lower_den=lower.denominator)
        ans.update({f'z{i}':int(v) for i,v in enumerate(z)})
    return ans


def run():
    with (HERE/'diagnostics.csv').open() as fp:
        rd={r['observation_id']:r for r in csv.DictReader(fp)}
    rows=[]
    for obs,dut,f in records():
        with (PRED/(obs+'.csv')).open() as fp:meta=list(csv.DictReader(fp))
        with np.load(PRED/(obs+'.npz')) as z:
            for idx,r in enumerate(meta):
                oid=r['observation_id'];d=rd[oid];p=str(idx)+'_'
                proof=classify(z[p+'C'],z[p+'s_dp'],z[p+'dp_ground_factor'])
                beta=float(Fraction(proof['proof_lower_num'],proof['proof_lower_den']))/float(r['weight'])
                floor=max(beta,float(d['refined_lower']))
                assert floor<=float(d['refined_upper'])+1.e-12
                if proof['status'] in ('strict','tied'):assert not floor
                rows.append(dict(observation_id=oid,graph=r['graph'],mult=r['mult'],frequency_ghz=f,dut=dut,
                                 certified_lower=floor,curvature_lower=beta,**proof))
    assert len(rows)==600
    write(HERE/'curvature.csv',rows)
    print(Counter(r['status'] for r in rows))
    for g in GRAPHS:print(g,Counter(r['status'] for r in rows if r['graph']==g))

if __name__=='__main__':run()
