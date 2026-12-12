"""A controlled full-matrix change of reference frame on a single legal developer input."""
from pathlib import Path
import sys,time
Z7=Path(__file__).resolve().parent
sys.path.insert(0,str(Z7.parent))
from ports import *
def norm(x):return np.linalg.norm(x,axis=(-2,-1))
def op(x):return np.linalg.norm(x,ord=2,axis=(-2,-1))
def forward(N,u):
    A,B,C,D=rf.blocks(N)
    return (A@u+B)@np.linalg.inv(C@u+D)
def design_case():
    y0=design()[1]
    with np.load(J/'data/val/0000.npz') as src:
        y=rf.mirror(src['y'])
    y0=y0.reshape(-1,4,4);y=y.reshape(-1,4,4)
    base=rf.cayley(y0);truth=rf.cayley(y)
    return y,base,truth-base
def run():
    t=clock();pc=cpu()
    y,b,u=design_case()
    phases=np.stack((y.real,y.imag),axis=1)/Q
    dist=np.min(np.abs((phases-np.floor(phases)-.5)*Q),axis=(1,2,3))
    rng=np.random.default_rng(261213854)
    def cn(shape):return rng.normal(size=shape)+1j*rng.normal(size=shape)
    def basis():
        q,r=np.linalg.qr(cn((8,8)));d=r.diagonal()
        return q*(d/abs(d))[None,:]
    rows=[];I=np.eye(4)
    X=np.concatenate((u,np.broadcast_to(I,u.shape)),axis=1)
    for i in range(8):
        left,right=basis(),basis()
        F=1.e-8*cn(u.shape);H=1.e-8*cn(rf.Y.shape)
        for e in (0,2,4,6,8,10):
            N=(left*np.geomspace(1.,10.**(-e),8)[None,:])@right.conj().T
            W=forward(N,u)
            std=forward(N,rf.Y)
            A,B,C,D=rf.blocks(N)
            for mode in ('clean','out','all'):
                w=W if mode=='clean' else W+F
                standards=std if mode!='all' else std+H
                item=dict(trial=i,exp=e,mode=mode,kappa=float(np.linalg.cond(N)),cases=len(y),
                          nonsymmetric=float(np.max(norm(W-W.swapaxes(-1,-2)))))
                try:
                    fitted,sv=rf.fit_chart(standards)
                    fitted=fitted*(np.vdot(fitted,N)/np.vdot(fitted,fitted))
                    a,_,c,_=rf.blocks(fitted)
                    delta=rf.decode(fitted,w)
                    q=rf.cayley(b+delta)
                    cond=op(np.linalg.inv(a-w@c))
                    # Algebraic perturbations use the original model and the fitted projective representative.
                    term1=op(np.concatenate((-np.broadcast_to(I,u.shape),w),axis=-1))*op(fitted-N)*norm(X)
                    term2=norm(w-W)*op(C@u+D)
                    bound=2*op(np.linalg.inv(I+b+delta))*op(np.linalg.inv(I+b+u))*cond*(term1+term2)
                    # Separate the direct floating-point defects of the two solves and Cayley maps.
                    relation=norm((a-w@c)@(delta-u)-
                        (np.concatenate((-np.broadcast_to(I,u.shape),w),axis=-1)@(fitted-N)@X+(w-W)@(C@u+D)))
                    bal=norm(q-y+2*np.linalg.inv(I+b+delta)@(delta-u)@np.linalg.inv(I+b+u))
                    audited=bound+2*op(np.linalg.inv(I+b+delta))*op(np.linalg.inv(I+b+u))*cond*relation+bal
                    cell=np.any(quant(q)!=quant(y),axis=(1,2))
                    item.update(identified=1,sv_last=float(sv[-1]),sv_gap=float(sv[-2]-sv[-1]),
                        fit_rel=rel(fitted,N),max_inverse=float(cond.max()),recovery_rel=rel(q,y),
                        max_error=float(norm(q-y).max()),bound_max=float(bound.max()),
                        linear_defect=float(relation.max()),cayley_defect=float(bal.max()),
                        audited_bound=float(audited.max()),stable=int((~cell).sum()),changed=int(cell.sum()),
                        entire=int(not cell.any()),certified=int((audited<dist).sum()),
                        false_certificate=int(((audited<dist)&cell).sum()),max_excess=float((norm(q-y)-audited).max()))
                except (ValueError,np.linalg.LinAlgError) as err:
                    item.update(identified=0,reason=str(err),entire=0)
                rows.append(item)
            wait=(cpu()-pc)/.18-(clock()-t)
            if wait>.01:time.sleep(wait)
    assert len(rows)==144
    p=Z7/'evidence'
    write_csv(p/'gl_cases.csv',rows)
    sums=[]
    for m in ('clean','out','all'):
        for k in (0,2,4,6,8,10):
            a=[r for r in rows if r['mode']==m and r['exp']==k]
            ok=[r for r in a if r['identified']]
            q=dict(mode=m,exp=k,trials=len(a),identified=len(ok),entire=sum(r['entire'] for r in a),
                stable=sum(r['stable'] for r in ok),certified=sum(r['certified'] for r in ok),
                false_certificate=sum(r['false_certificate'] for r in ok),total=len(a)*len(u))
            if ok:q.update(median_rel=float(np.median([r['recovery_rel'] for r in ok])),
                      max_rel=max(r['recovery_rel'] for r in ok),max_excess=max(r['max_excess'] for r in ok))
            sums.append(q)
    write_csv(p/'gl_summary.csv',sums)
    print('Cases',len(rows),'CPU',cpu()-pc,'wall',clock()-t,'failures',sum(1-r['identified'] for r in rows))
if __name__=='__main__':run()
