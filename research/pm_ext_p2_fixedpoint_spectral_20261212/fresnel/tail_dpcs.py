"""Post-fit mechanism check on PP training data only. No material/held measurements."""
import numpy as np
from physics import *
from masked import reference
from cie3d import _ReceiverSubspace
from evaluate import csvwrite

def ceiling(t,f):
    with np.load(OUT/t/f'input/{f}.npz') as z:b=S(f=f,**dict(z))
    block,ep,d=reference(b)
    sub=_ReceiverSubspace(block,np,np.dtype('complex128'),.10)
    H=b.h/b.scale
    Y=b.data/b.scale
    chosen=sub.dpcs()
    rng=np.random.default_rng(123)
    a=rng.standard_normal(b.e.shape)+1j*rng.standard_normal(b.e.shape)
    proj=sub.project(a)
    correction=ep+block.green(chosen)-(b.e+b.g@chosen)
    difference=block.green(proj)-b.g@proj
    rows=[]
    for ids,src,_ in sub.groups:
        h=H[ids]
        vals,u=np.linalg.eigh(h@h.conj().T)
        sigma=np.sqrt(np.maximum(vals,0))
        tail=sigma<=.1*sigma[-1]
        # H^T=conj(V) Sigma U^T, hence U^T U_tail without conjugation.
        sigmax=sigma[-1]
        limit=sigma[tail].max(initial=0)
        delta=d*norm(sigma[:,None]*(u.T@u[:,tail])*sigma[tail]) if tail.any() else 0.
        op=d*np.linalg.svd(sigma[:,None]*(u.T@u[:,tail])*sigma[tail],compute_uv=False)[0] if tail.any() else 0.
        bound=d*sigmax*limit
        assert op<=bound+1e-11 and bound<=.050000001
        qt=u[:,tail]@u[:,tail].conj().T
        for j in src:
            y=Y[ids,j]
            a0=1j*d*h.T@(qt@y)
            effect=norm(difference[:,j])/norm(proj[:,j])
            assert effect<=op+1e-10
            assert np.count_nonzero(~tail)==sub.ranks[j]
            defect=norm(a0-correction[:,j])/norm(b.e[:,j])
            assert defect<1e-11
            rows.append(dict(target=t,f_MHz=f,source=int(j),receivers=len(ids),rank=int(sub.ranks[j]),
                       relative_sigma_tail=limit/sigmax,op_bound=bound,op=op,op_fro=delta,
                       leakage_constant=norm(a0)/norm(b.e[:,j]),tail_fraction=norm(qt@y)/norm(y),
                       constant_check=defect,random_action=effect))
    return rows

if __name__=='__main__':
    rows=[]
    for t in TARGETS:
        part=[r for f in FIT_MHZ for r in ceiling(t,f)]
        for key in ('rank','receivers','relative_sigma_tail','op_bound','op','leakage_constant','tail_fraction','constant_check'):
            v=np.array([r[key] for r in part])
            print(t,key,v.min(),np.median(v),v.max(),flush=True)
        rows.extend(part)
    assert len(rows)==2106
    csvwrite('dpcs_tail.csv',rows)
