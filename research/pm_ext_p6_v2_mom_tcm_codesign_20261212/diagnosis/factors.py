"""Two path-exact decompositions. The first needs no optimizer, the second needs its gradient."""
from tangent import *
LABELS=('incompatibility','residual','weak')
MECH=('grid','noise','ridge','smooth','gradient')

def factors(values,labels,y,signal):
    assert len(values)==len(labels)
    terms=np.stack(values)
    err=rel(terms.sum(0),y)
    assert err<2.e-8,err
    info={}
    for tag,c in zip(labels,terms):
        info[tag]=la.norm(c)/la.norm(signal)
        info[tag+'_absolute']=la.norm(c)*SIG/np.sqrt(len(y)/2)
        info[tag+'_signed']=float(c@y/(y@y))
        info[tag+'_to_error']=la.norm(c)/la.norm(y)
        info[tag+'_excluded']=la.norm(y-c)/la.norm(signal)
    info.update(total=la.norm(y)/la.norm(signal),closure=err)
    return info

def run():
    start=now()
    arrays={};rows=[];endpoint=[]
    truth=parents()
    archive=read(OUT/'components.npz')
    for name in NAMES:
        d=D[name];m=fixture(name)
        legal,score,fit,_=oldset(name)
        for i,obj in enumerate(CASES):
            key=f'{name}_{i+1:02}'
            x0=project(truth['fine'][i])
            x1=fit['x'][i]
            sx=.1*np.sqrt(len(x0))
            a,h=[e.real(archive[key+'_n6_'+s].T).T/SIG for s in ('A','H')]
            # rows are the signal, grid defect, displacement term and total, all whitened
            ap,hp,n,err=path(m,d,x0,x1,(a[2],h[2]))
            A=ap/sx
            H=hp/sx
            u,s,v=la.svd(ap,full_matrices=False)
            for tau in (.5,1.,2.):
                k=s>=tau
                trans=((hp@v[k].T)/s[k])@u[:,k].T
                values=[h[1]-trans@a[1],trans@a[3],(H@v[~k].T)@(v[~k]@(x1-x0))]
                stats=factors(values,LABELS,h[3],h[0])
                arrays[key+f'_tsvd_{tau:g}']=np.stack(values)
                rows.append(dict(arm=name,object=obj,threshold=tau,key=key,
                    gain=float(la.svdvals(trans)[0]),**stats))
            # Physical coordinates with no sx, gradient convention for the half sum of squares.
            a1=deriv(m,d,x1)[0]/sx
            r=old.prior(5)
            ridge=r[:125].T@r[:125]
            smooth=r[125:].T@r[125:]
            noise=e.real(legal['y'][i]-score['target'][i])/SIG
            grad=a1.T@(a[3]-noise)+(ridge+smooth)@x1
            matrix=a1.T@A+ridge+smooth
            # This is not a symmetric Hessian. It combines an endpoint and a path Jacobian.
            op=la.solve(matrix.T,H.T).T
            values=[h[1]-op@(a1.T@a[1]),op@(a1.T@noise),-op@(ridge@x0),-op@(smooth@x0),op@grad]
            stats=factors(values,MECH,h[3],h[0])
            arrays[key+'_gradient_terms']=np.stack(values)
            cnd=float(np.linalg.cond(matrix))
            endpoint.append(dict(arm=name,object=obj,key=key,cond=cnd,
                gradient_norm=la.norm(grad),near_zero=int((x1<1.e-7).sum()),
                **stats))
        print(name,cost(start),flush=True)
    tab('transfer_parts.csv',rows)
    tab('transfer_medians.csv',summary(rows,['arm','threshold'],list(rows[0])[4:]))
    tab('endpoint_parts.csv',endpoint)
    tab('endpoint_medians.csv',summary(endpoint,['arm'],list(endpoint[0])[3:]))
    np.savez_compressed(OUT/'factor_arrays.npz',**arrays)
    receipt('factors',start,max_cond=max(r['cond'] for r in endpoint),max_closure=max(r['closure'] for r in rows+endpoint))

if __name__=='__main__':run()
