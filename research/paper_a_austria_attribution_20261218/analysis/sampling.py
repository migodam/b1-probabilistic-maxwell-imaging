"""Finite-population directional experiment. 'freeze' reads only the old training states."""
import os,sys,csv,json,time
from pathlib import Path
import numpy as np
from numpy.linalg import norm
from itertools import combinations,product
from cross_haar import filename,IDs,labels,subj,split,METHODS,training
from study import ps
home=Path(__file__).resolve().parent
out=home.parents[1]/'.artifacts'/home.name/'sampler'
out.mkdir(parents=True,exist_ok=True)
levels=['all','A5','D10','D20']
conditions=list(product(IDs,METHODS,('prefix','last')))
def dump(key,rows):
    with (home/'data'/('sampling_'+key+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
def spectra(U,center=False):
    B=U-U.mean(0) if center else U
    E=np.maximum(np.linalg.eigvalsh(B@B.T)[::-1],0.)
    prob=E/E.sum()
    return dict(energy=E.sum(),top=prob[0],PR=1/(prob@prob),
        erank=np.exp(-prob@np.log(np.maximum(1.e-300,prob))),**{'p'+str(i+1):v for i,v in enumerate(prob)})
def unit(x):return x/np.maximum(1.e-30,norm(x,axis=-1,keepdims=True))
def cosine(x,y):return (unit(x)*unit(y)).sum(-1)
def spread(g):return np.stack([g,*[v.T for v in split(g.T)]])
def policies(G,power,prev):
    # Every C row multiplies the same six contribution gradients before projection.
    def prob(d):
        d=np.asarray(d);assert d.min()>0.
        return d/d.sum()
    gs=G[:3].sum(0);gw=G[3:].sum(0);c=min(gs@gw,0.)
    yield 'all',np.array([1.]),np.ones((1,6))
    yield 'PCGrad',np.array([1.]),np.array([[1-c/(gs@gs)]*3+[1-c/(gw@gw)]*3])
    n=norm(G,axis=1)
    for name,p in [('uniform1',np.ones(6)/6),('power1',prob(power)),('norm1',prob(n))]:
        yield name,p,np.eye(6)/p[:,None]
    i,j=np.indices((6,6));q=prob(n)
    yield 'norm2wr',np.outer(q,q).ravel(),(np.eye(6)[i.ravel()]+np.eye(6)[j.ravel()])*.5/q
    i,j=np.triu_indices(6,1);P=np.eye(6)[i]+np.eye(6)[j];mask=(i<3)&(j>=3)
    for name,w in [('strata',np.ones(9)),('strataNorm',(n[i]*n[j])[mask])]:
        r=prob(w);inc=r@P[mask]
        yield name,r,P[mask]/inc
    r=np.ones(15)/15
    yield 'uniform2',r,3*P
    det=1.-cosine(G[i],G[j])**2
    for name,w in [('DPPunit',det),('DPP',det*(n[i]*n[j])**2)]:
        r=prob(w)
        yield name,r,P/(r@P)
    for name,g in [('pairNorm',G),('prefixNorm',prev)]:
        if g is None:continue
        r=prob(norm(P@g,axis=1))
        yield name,r,P/(5*r[:,None])
def freeze():
    stamp=time.perf_counter();cpu=time.process_time();spect=[];metrics=[];details=[];older={}
    for a,m,mode in conditions:
        with np.load(filename(a,m,mode)) as z:
            G=np.einsum('fij,fi->fj',z['A'].reshape(6,272,-1),z['y'])
            x=z['x'];power=1/(6*z['w'])-float(z['nu'])
        assert np.all(power>0) and x.min()>=0 and x.max()<=12
        r=dict(a=a,case=labels[a],method=m,mode=mode)
        for lab,h in zip(levels,spread(G)):
            for kind,U in [('physical',h),('unit',unit(h))]:
                s=U[:3].sum(0);w=U[3:].sum(0)
                spect.append(dict(**r,level=lab,kind=kind,cos=cosine(s,w),imbalance=norm(s)/norm(w),
                  cancellation=norm(s+w)/(norm(s)+norm(w)),**spectra(U)))
        rows=[];total=G.sum(0)
        for name,p,C in policies(G,power,older.get((a,m))):
            est=C@G
            avg=p@est;bias=norm(avg-total)/norm(total)
            if name!='PCGrad':assert bias<2.e-12 and np.isclose(p.sum(),1.)
            var=p@(norm(est-avg,axis=1)**2)
            rel=var/(total@total)
            metrics.append(dict(**r,policy=name,events=len(p),bias=bias,variance=var,relative=rel,cv=np.sqrt(rel),
                         effective_events=1/(p@p),minprob=min(p)))
            for j,(weight,v) in enumerate(zip(p,C)):
                details.append(dict(**r,policy=name,event=j,p=weight,**{f'c{k+1}':q for k,q in enumerate(v)}))
            rows.append((name,p.tolist(),C.tolist()))
        if mode=='prefix':older[a,m]=G
        np.savez(out/f'{a}_{m}_{mode}.npz',x=x,G=G,policy=json.dumps(rows))
    dump('gram',spect);dump('variance',metrics);dump('events',details)
    dump('timing_train',[dict(states=len(conditions),wall=time.perf_counter()-stamp,cpu=time.process_time()-cpu)])
    print('Training-only rules frozen',len(conditions),len(details),flush=True)
def assess():
    files=[out/f'{a}_{m}_{mode}.npz' for a,m,mode in conditions]
    assert all(f.exists() for f in files)
    from long_score import old
    stamp=time.perf_counter();cpu=time.process_time()
    ref={a:old.ar.project(old.ar.source(*subj[a])[1],20).ravel() for a in IDs}
    dist=[];mat=[];comparison=[];totals=[];objects={};i,j=np.triu_indices(7,1)
    for (a,m,mode),path in zip(conditions,files):
        z=np.load(path);x=z['x'];G=z['G'];U=G.sum(0);e=x-ref[a]
        objects[a,m,mode]=x
        for name,p,C in json.loads(str(z['policy'])):
            p=np.array(p);du=-np.array(C)@G
            b=du.copy()
            du[:,x==0]=np.maximum(du[:,x==0],0)
            du[:,x==12]=np.minimum(du[:,x==12],0)
            md=-du@e;td=-du@U;su=md>0;st=td>0
            base=dict(a=a,case=labels[a],method=m,mode=mode,policy=name)
            rel=abs((p@b+U)@e)/(norm(e)*norm(U))
            if name!='PCGrad':assert rel<2.e-12
            mat.append(dict(**base,good=p@su,train=p@st,both=p@(su&st),unconstrained=p@(-b@e>0),
                projected_material=p@md,expected_angle=p@(-cosine(du,e)),expected_training=p@td,mean_norm=p@norm(du,axis=1),
                avg_material_unclipped=p@(-b@e),identity_error=rel))
    def array(m,mode):
        return np.array([ref[a] if m=='reference' else objects[a,m,mode] for a in IDs[:-1]])
    truth=spread(array('reference','target'))
    for m,mode in [('reference','target')]+list(product(METHODS,('prefix','last'))):
        for lab,U,F in zip(levels,spread(array(m,mode)),truth):
            start=dict(method=m,mode=mode,level=lab)
            dist0=norm(F[i]-F[j],axis=1);dd=norm(U[i]-U[j],axis=1);cs=cosine(U[i],U[j])
            totals.append(dict(**start,**spectra(U,True),varfrac=spectra(U,True)['energy']/spectra(F,True)['energy'],
                        dist_ratio=np.median(dd/dist0),min_ratio=min(dd/dist0),cos=np.median(cs),
                        pairwise_pearson=np.corrcoef(dd,dist0)[0,1]))
            for k in range(21):
                dist.append(dict(**start,left=labels[IDs[i[k]]],right=labels[IDs[j[k]]],d=dd[k],ref=dist0[k],
                    ratio=dd[k]/dist0[k],cos=cs[k]))
    dump('directions',mat);dump('samples',totals);dump('distances',dist)
    dump('timing_offline',[dict(states=len(files),wall=time.perf_counter()-stamp,cpu=time.process_time()-cpu)])
    print('Scored',len(mat),'direction expectations,',len(dist),'material pairs incl. layers and references')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='assess':assess()
    else:raise ValueError(sys.argv[1])
