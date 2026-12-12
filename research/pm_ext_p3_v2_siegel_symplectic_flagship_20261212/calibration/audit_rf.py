"""Independent verification from saved arrays and integer certificates.

Only the standard library and NumPy are used. This file imports no study
solver, scorer, figure code, BM routine or helper. No archive is modified.
"""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import csv
from fractions import Fraction as Rat
from pathlib import Path
from collections import Counter
import numpy as np
from numpy.linalg import norm,solve
if not __debug__:raise RuntimeError('Run without Python -O')
here=Path(__file__).resolve().parent
root=Path(os.environ.get('V2_RF_STORE',here.parents[2]/'.artifacts'/here.parent.name/here.name))
F=2**27
F2=F**2


def table(path):
    with path.open() as fp:return list(csv.DictReader(fp))


def binary(C):
    """Integer max-sum recursion retaining the complete separator on the ring."""
    assert C.shape==(64,64) and np.array_equal(C,C.T) and not np.diag(C).any()
    item={(i,j):float(C[i,j]).as_integer_ratio() for i in range(64) for j in range(i+1,64) if C[i,j]}
    assert all(j-i<=2 or j-i>=62 for i,j in item)
    den=max(d for _,d in item.values())
    edges={(i,j):v*(den//d) for (i,j),(v,d) in item.items()}
    dp={(u,1,u):u*edges.get((0,1),0) for u in (1,-1)}
    for j in range(2,64):
        ans={}
        for (u,p,q),score in dp.items():
            for t in (-1,1):
                v=score+t*(edges.get((j-2,j),0)*p+edges.get((j-1,j),0)*q)
                if j==62:v+=t*edges.get((0,j),0)
                if j==63:v+=t*(edges.get((0,j),0)+u*edges.get((1,j),0))
                ans[u,q,t]=max(ans.get((u,q,t),v),v)
        dp=ans
    return edges,den,max(dp.values())


def evaluate(edges,sign):
    assert len(sign)==64 and all(abs(s)==1 for s in sign)
    return sum(v*int(sign[i])*int(sign[j]) for (i,j),v in edges.items())


def gram(L):
    assert L.dtype==np.int64
    # The integer Cauchy bound controls every partial dot product.
    assert all(sum(int(x)**2 for x in row)<2**61 for row in L)
    return (L@L.T).tolist()


def check_dual(edges,den,best,L,d,k,reported):
    """Check exact diagonal dominance on all entries without rounding C."""
    g=gram(L)
    p,q=float(k).as_integer_ratio()
    assert p>0
    rem=[(int(t)-g[i][i])-sum(map(abs,g[i]))+abs(g[i][i]) for i,t in enumerate(d)]
    rem=[r*p*den for r in rem]
    for (i,j),v in edges.items():
        term=g[i][j]*p*den
        change=abs(term+v*q*F2)-abs(term)
        rem[i]-=change;rem[j]-=change
    assert min(rem)>=0
    bound=Rat(sum(map(int,d))*p,F2*q)
    assert Rat(float(reported))>=bound>=Rat(2*best,den)


def proof(edges,den,s,rec,L,scale):
    status=rec['status']
    w={(i,j):v*int(s[i])*int(s[j]) for (i,j),v in edges.items()}
    if status=='strict':
        g=gram(L);p,q=float(scale).as_integer_ratio()
        rem=[-sum(map(abs,row))*p*den for row in g]
        for (i,j),v in w.items():
            a=v*q*F2
            rem[j-1]+=a
            if i:
                rem[i-1]+=a
                t=g[i-1][j-1]*p*den
                change=abs(t+a)-abs(t)
                rem[i-1]-=change;rem[j-1]-=change
        assert min(rem)>0
    elif status=='tied':
        assert min(w.values())>0 and len(w)==62
        assert set(w)=={(i,i+1) for i in range(1,63) if i!=32}|{(0,63)}
    elif status=='nontight':
        z=[int(rec[f'z{i}']) for i in range(64)]
        terms=[v*(z[i]-z[j])**2 for (i,j),v in w.items()]
        a=sum(terms);b=sum(map(abs,terms));m=max(t*t for t in z)
        assert a<0 and a==int(rec['energy_num']) and b==int(rec['abs_num'])
        assert den==int(rec['denominator']) and m==int(rec['max_squared'])
        assert Rat(a*a,2*m*b*den)==Rat(int(rec['proof_lower_num']),int(rec['proof_lower_den']))
    else:raise ValueError(status)


def primal(edges,den,best,V,rec):
    Q=np.trunc((F-1)*V).astype(np.int64)
    g=gram(Q)
    assert max(row[i] for i,row in enumerate(g))<=F2
    gain=2*(sum(v*g[i][j] for (i,j),v in edges.items())-F2*best)
    assert gain==int(rec['numerator']) and den*F2==int(rec['denominator'])


def forward(M,y):
    H=M[:64,:64]@y+M[:64,64:]
    G=M[64:,:64]@y+M[64:,64:]
    return solve(G.T,H.T).T


def inverse(M,w):
    x=solve(M[:64,:64]-w@M[64:,:64],w@M[64:,64:]-M[:64,64:])
    return (x+x.T)*.5


def rel(x,y):return 100*norm(x-y)/norm(y)


def run():
    case={r['observation_id']:r for r in table(here/'results.csv')}
    diag={r['observation_id']:r for r in table(here/'diagnostics.csv')}
    cut={r['observation_id']:r for r in table(here/'curvature.csv')}
    prim={(r['observation_id'],r['rank'],r['budget']):r for r in table(here/'rational_primal.csv')}
    assert case.keys()==diag.keys()==cut.keys() and len(case)==600 and len(prim)==2400
    rows=[]
    for file in sorted((root/'predictions').glob('array_n64_*.npz')):
        ext_meta=table(root/'refined'/file.with_suffix('.csv').name)
        def load(folder):
            with np.load(root/folder/file.name,allow_pickle=False) as f:return dict(f)
        main=load('predictions');ext=load('refined');legal=load('legal');truth=load('truth')
        for idx,m in enumerate(ext_meta):
            oid=m['observation_id'];r=case[oid];d=diag[oid];c=cut[oid];p=str(idx)+'_'
            assert int(r['idx'])==idx and file.stem==r['parent']
            def grab(key):return main[p+key]
            e,D,opt=binary(grab('C'));s=grab('s_dp')
            assert evaluate(e,s)==opt
            proof(e,D,s,c,grab('dp_ground_factor'),r['exact_scale'])
            passed=0
            for label in ('bm','old','r2','r4'):
                cand=grab('s_'+label if label in ('bm','old') else label+'_s')
                assert int(evaluate(e,cand)==opt)==int(r[label+'_opt'])
            for name in ('bm','r2','old'):
                assert int(evaluate(e,ext[p+name+'_alt'])==opt)==int(d[name+'_int_opt'])
            for tag in ('r2','r4','round','exact'):
                check_dual(e,D,opt,grab(tag+'_dual_factor'),grab(tag+'_dual_int'),r[tag+'_scale'],r[tag+'_upper'])
                passed+=1
            for label in ('r2','r4'):
                rerun=int(d[label+'_rerun']);key=p+label+'_'
                if rerun:
                    check_dual(e,D,opt,ext[key+'dual_factor'],ext[key+'dual_int'],m[label+'_scale'],m[label+'_upper'])
                    passed+=1
                for budget,pack in [('short',main),('long',ext if rerun else main)]:
                    primal(e,D,opt,pack[key+'V'],prim[oid,label,budget])
            j={'1':0,'20':1}[r['mult']]
            w0=legal['base_w'][j,0];w1=legal['target'][j]
            # Test the stored chart through both the wave inverse and external loads.
            tests=[(main,'bm_',r,'bm_'),(main,'bm_' if int(r['shared']) else 'dp_',r,'dp_')]
            if int(d['bm_flips']):tests.append((ext,'alt_',d,'alt_'))
            ue=[];he=[]
            for pack,label,src,out in tests:
                tag=p+label;M=pack[tag+'M'];u=pack[tag+'u'];h=pack[tag+'h']
                delta=inverse(M,w1)-inverse(M,w0)
                pred=np.stack([forward(M,inverse(M,w0)+u+load) for load in legal['loads']])
                ue.append(rel(delta,u));he.append(rel(pred,h))
                assert max(ue+he)<1.e-5
                for name,val in [('u_pct',rel(u,truth['u'])),('held_pct',rel(h[0],truth['held'][0])),
                                 ('cross_pct',rel(h[1],truth['held'][1]))]:
                    assert abs(val-float(src[out+name]))<1.e-7
            rows.append(dict(observation_id=oid,status=c['status'],dual=passed,primal=4,arms=len(tests),
                             max_admittance_pct=max(ue),max_held_pct=max(he)))
    assert len(rows)==600 and set(case)=={r['observation_id'] for r in rows}
    print(Counter(r['status'] for r in rows))
    print({k:sum(r[k] for r in rows) for k in ('dual','primal','arms')})
    print({k:max(r[k] for r in rows) for k in ('max_admittance_pct','max_held_pct')})
    with (here/'replay.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=tuple(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)


if __name__=='__main__':run()
