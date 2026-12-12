"""Common finer mesh assessment and exact finite-section invisibility."""
from refine import *
from score import res,metrics
def project_to_fine(xs,n,desired=FINE):
    lo=np.maximum(np.arange(n)[:,None]/n,np.arange(desired)[None,:]/desired)
    hi=np.minimum((np.arange(n)[:,None]+1)/n,(np.arange(desired)[None,:]+1)/desired)
    b=np.maximum(hi-lo,0)*desired
    return np.einsum('abc,ai,bj,ck->ijk',xs.reshape(n,n,n),b,b,b,optimize=True).ravel()
def ambiguity(lam,v):
    rows=[];arr={}
    for n in [6,12]:
        if n==12:V=v
        else:
            phi,_=basis(12);V=aggregate(phi,6).reshape(6**3,-1)
        # Impose no labels or true image priors. Material moments are symmetric and real.
        k=len(lam);i,j=np.triu_indices(k)
        A=V.reshape(len(V),k,k)[:,i,j]
        u,s,vt=np.linalg.svd(A,full_matrices=False)
        rank=int((s>1e-12*s[0]).sum())
        rnd=1.-2*(np.indices((n,)*3).sum(axis=0).ravel()%2)
        z=rnd-u[:,:rank]@(u[:,:rank].T@rnd)
        r=dict(n=n,rank=rank,total=len(V),columns=len(i),threshold=1e-12,
              last_kept=s[rank-1]/s[0],first_rejected=s[rank]/s[0] if rank<len(s) else None)
        if len(V)>rank:
            z/=abs(z).max()
            xp=5.5*(1.+z);xm=5.5*(1.-z)
            ma=(xp@V).reshape(k,k);mb=(xm@V).reshape(k,k)
            sp,hp,_=measure(FREQ,lam,ma)
            sm,hm,_=measure(FREQ,lam,mb)
            r.update(material=norm(xp-xm)/norm(xp),mass=norm(ma-mb)/norm(ma),
                waves=norm(sp-sm)/norm(sp),probe=norm(hp-hm)/norm(hp))
            assert r['mass']<1e-8
            arr['plus'+str(n)]=xp;arr['minus'+str(n)]=xm
        rows.append(r);arr['sv'+str(n)]=s
    save_csv(WORK/'ambiguity.csv',rows)
    np.savez_compressed(WORK/'ambiguity.npz',**arr)
def main():
    lam,v=assemble()
    ambiguity(lam,v)
    rows=[];mats={}
    for p in sorted((WORK/'fits').glob('*.npz')):
        name,method=p.stem.rsplit('_',1)
        with np.load(p) as d:
            x=d['x'];x0=d['x0'];idx=int(d['idx'])
            assert str(d['sha'])==hashlib.sha256((BASE/'24/legal'/(name+'.npz')).read_bytes()).hexdigest()
        assert x.min()>=-1e-9 and x.max()<=12+1e-9
        hist=list(csv.DictReader(p.with_suffix('.csv').open()))
        assert float(hist[idx]['train'])==min(float(r['train']) for r in hist if float(r['sec'])<=90.)
        mats[p.stem]=x
        for which,vector in [('start',x0),('end',x)]:
            S,H,a=measure(FREQ,lam,(vector@v).reshape(len(lam),-1))
            for n in (24,32):
                with np.load(BASE/str(n)/'vault'/(name+'.npz')) as z:w=dict(z)
                xs=w['xs'];xt=project_to_fine(xs,n);mask=project_to_fine((xs>=.30).astype(float),n)
                mats[name+'_ref'+str(n)]=xt
                J=(vector>=.3).astype(float)
                u=J@mask
                iou=u/(J.sum()+mask.sum()-u)
                rel=np.sqrt(1+((vector@vector)-2*vector@xt)*(n/FINE)**3/(xs@xs))
                m=metrics(vector,xt)
                for lab,pred,t,b,noisy in [('fit',S[:-1],w['S'][:-1],w['b'][:-1],w['sn'][:-1]),
                    ('H1',H[:-1],w['H'][:-1],w['hb'][:-1],w['hn'][:-1]),
                    ('H2',S[-1],w['S'][-1],w['b'][-1],w['sn'][-1])]:
                    m[lab]=res(pred,t,b)
                    m[lab+'sigma']=norm(pred-noisy)/np.sqrt(pred.size)/NOISE
                m['pass']=int(m['iou']>.5 and m['rel']<.5 and max(m['H1'],m['H2'])<.30)
                rows.append(dict(case=name,method=method,point=which,reference=n,selected=idx,wall=hist[-1]['sec'],
                   warm=hist[-1]['warm'],cpu=hist[-1]['cpu'],selected_s=hist[idx]['sec'],audits=len(hist),
                   reason=hist[-1]['reason'],rel_fine=rel,iou_fine=iou,**m))
    save_csv(WORK/'scores.csv',rows)
    np.savez_compressed(WORK/'estimates.npz',**mats)
    print('refined scores',len(rows))
if __name__=='__main__':main()
