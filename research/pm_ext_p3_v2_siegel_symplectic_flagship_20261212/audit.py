"""Independent offline checks of all new raw observations, saved endpoints and the SDP failure."""
from base import *
from itertools import product
p=O/'blind'
Z=np.ones((256,12))
def raw(s,a,b,g):
    # Direct loop over patterns. Use the right-resolvent form independently of load_transfer.
    r=[]
    for gamma in g:
        U=s[np.ix_(b,b)]
        h=np.linalg.solve(np.eye(8)-U@np.diag(gamma),s[np.ix_(b,a)])
        r.append(s[:,a]+s[:,b]@(gamma[:,None]*h))
    return np.array(r)
def audit():
    assert (p/'blind_seal.json').exists() and (p/'combo_seal.json').exists()
    d=load(p/'legal/design.npz');a=d['active'];b=np.setdiff1d(np.arange(12),a)
    Z[:,b]=np.array(list(product([1.,-1.],repeat=8)))
    mat=read(E/'blind_material.csv');node=read(E/'blind_nodes.csv')
    discrete=read(E/'equal_nodes.csv')
    rows=[];hcheck=[]
    for obj in sorted(set(x['obj'] for x in mat)):
        v=load(p/'vault'/(obj+'.npz'))
        t=v['s'][:4,:12,:12]
        w=np.array([raw(s,a,b,g) for s,g in zip(v['s'],v['g'])])
        ew=rel(w[:,:,a,:],v['w']);eh=rel(w[:4,:,12:],v['h'])
        err=0.;marg=np.inf
        for db in ['65','80']:
            f=obj+'_'+db+'.npz'
            for r in mat:
                if (r['obj'],r['db'])!=(obj,db) or r['method']=='coarse_truth':continue
                x=load(p/'pred'/r['method']/f)['x']
                ref=v['x'].reshape(6,2,6,2,6,2).mean((1,3,5))
                err=max(err,abs(rel(x,ref)-float(r['rel6'])))
                assert np.min(x)>=-1e-12 and np.max(x)<14.0000000001
            for arm in ['orig','cayley','chord','project']:
                for k,key in [(9,'nine_'),(24,'net_')]:
                    z=load(p/'pred'/(key+arm)/f)
                    wtn=load(p/'pred'/f'equal{k}_{arm}'/f)
                    orient=z['stale']*wtn['sg']
                    assert np.array_equal(z['stale'],v['pol'])
                    assert np.max(np.linalg.svd(z['s'],compute_uv=False))<1.+1.e-10
                    for j,net in enumerate(z['s']):
                        delta=Z[:,:,None]*net*Z[:,None,:]-t[j]
                        cost=np.sum(abs(delta)**2,axis=(1,2))
                        sortedcost=np.sort(cost)
                        marg=min(marg,sortedcost[1]-sortedcost[0])
                        best=Z[np.argmin(cost)]
                        near=next(r for r in discrete if (r['obj'],r['db'],r['arm'],int(r['n']),int(r['k']))==(obj,db,arm,k,j))
                        assert mask(best*orient[j])==near['miss']
                        if k==24:
                            sign=load(p/'pred'/('graph_'+arm)/f)['sg'][j]
                            col=next(r for r in node if (r['obj'],r['db'],r['arm'],int(r['k']))==(obj,db,arm,j))
                            assert mask(best*sign)==col['sign_joint']
                        if float(near['true_lam'])<=0 and near['miss']=='-':
                            # KKT failure and a feasible rank-two improvement. Score = full double sum.
                            S=best[:,None]*net*best
                            P=(S.conj()*t[j]).real;np.fill_diagonal(P,0.)
                            A=np.diag(P.sum(1))-P
                            l,vec=np.linalg.eigh(A[np.ix_(b,b)])
                            q=np.zeros(12);q[b]=vec[:,0]
                            step=.005;V=np.stack([np.cos(step*q),np.sin(step*q)],1)
                            inc=np.sum(P*(V@V.T-1.))
                            assert inc>0.
                            hcheck.append(dict(obj=obj,db=db,k=j,arm=arm,n=k,eig=l[0],
                                gap2=sortedcost[1]-sortedcost[0],rank2_gain=inc,unit_error=abs((V*V).sum(1)-1).max()))
        rows.append(dict(obj=obj,raw_error=ew,h1_error=eh,material_error=err,min_discrete_gap=marg))
        assert max(ew,eh,err)<1.e-11 and marg>0.
    write(E/'audit.csv',rows);write(E/'rank2.csv',hcheck)
    print(len(rows),'objects checked, non-tight physical scores',len(hcheck))
if __name__=='__main__':audit()
