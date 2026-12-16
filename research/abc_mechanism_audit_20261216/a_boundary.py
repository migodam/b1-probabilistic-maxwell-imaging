"""Post hoc sensitivity of the original active-set solver to reduction order.
The 16 arithmetic orders use the same real Jacobian at each archived point.
No label, return selection, accepted state or model hyperparameter is changed."""
from a_same import *
def probe(z,Z,Q,g,lam,x,free,goal,mixed):
    # Single-precision real GEMM. Split at equal contiguous row blocks and add
    # in the two possible orders. All Gram matrices refer to the same residual.
    out=[]; nom=x+free
    def mask(v):return ((x+v<0)&(g>0))|((x+v>12)&(g<0))
    ref=mask(free)
    def proposal(a,fn,hit):
        u=np.where(hit,np.where(g>0,0.,12.)-x,0.)
        aa=np.where(hit[None,:]|hit[:,None],0.,a)+np.diag(hit.astype(float))
        p=u-fn(aa,np.where(hit,0.,g+a@u));p=np.clip(p+x,0.,12.)-x
        w=np.clip(x-g/a.diagonal(),0.,12.)-x
        def opt(s):
            n=-g@s;l=np.clip(n/max(s@(a@s),1e-28),0.,1.)
            return l*(n-.5*l*(s@(a@s))),s*l
        b,y=opt(p);c,v=opt(w)
        return y if b>=c else v
    def mixed_solve(a,b):return inv(a.astype('f')).astype('d')@b
    def rec(tag,h,fn):
        a=h+lam*h.diagonal().mean()*np.eye(len(x))
        v=-fn(a,g);t=mask(v)
        p=proposal(a,fn,t)
        dp=np.flatnonzero(t!=ref)
        alt=proposal(h0+lam*h0.diagonal().mean()*np.eye(len(x)),solve,t)
        md=lambda q: norm(q-goal)/norm(goal)
        return dict(object=z['object'],band=z['band'],method=z['method'],row=z['row'],reduction=tag,active=int(t.sum()),changed=len(dp),
          voxel=' '.join(map(str,dp)),signed_margin64=' '.join(str(float(nom[i]-(0 if g[i]>0 else 12))) for i in dp),
          signed_margin32=' '.join(str(float(x[i]+v[i]-(0 if g[i]>0 else 12))) for i in dp),
          gram_change=norm(h-h0)/norm(h0),free_diff=norm(v-free)/norm(free),step_rel=md(p),only_mask_rel=md(alt))
    h0=Z.T@Z+.5*Q
    out.append(rec('double',h0,solve))
    U=Z.astype('f')
    for n in (1,2,3,4,6,8,12,16):
        prods=[w.T@w for w in np.split(U,n)]
        for rev in (0,1):
            h=sum(prods[::-1] if rev else prods).astype(float)+.5*Q
            out.append(rec(str(n)+('_back' if rev else '_forward'),h,mixed_solve))
    # Single-coordinate mask counterfactuals. Never fed back to Trial.gn.
    for j in np.flatnonzero(abs(nom-np.where(g>0,0.,12.))<.001):
        t=ref.copy();t[j]=~t[j]
        step=proposal(h0+lam*h0.diagonal().mean()*np.eye(len(x)),solve,t)
        changes.append(dict(object=z['object'],band=z['band'],method=z['method'],row=z['row'],voxel=j,
           active64=int(ref[j]),gap64=nom[j]-(0 if g[j]>0 else 12),gap32=x[j]+mixed[j]-(0 if g[j]>0 else 12),
           ref_rel=out[0]['step_rel'],one_change_rel=norm(step-goal)/norm(goal)))
    return out
changes=[]
if __name__=='__main__':
    import a_precision
    rows=a_precision.main(diagnose=True)
    if rows:
        save(D/'A_boundary.csv',rows)
        import a_boundary
        if a_boundary.changes:save(D/'A_switch.csv',a_boundary.changes)
        for k in range(0,len(rows),17):
            a=rows[k:k+17];t=a[0]
            print(t['object'],t['method'],t['row'],t['step_rel'],np.round([min(y['step_rel'] for y in a[1:]),max(y['step_rel'] for y in a[1:])],7))
            print('changes',[(r['voxel'],r['signed_margin64'],r['signed_margin32'],r['only_mask_rel']) for r in a if r['changed']][:4])
