"""All-state support functions and direct verification of each balanced acquisition."""
from core import *
from certificates import known_matrix
import joint_bound as jb
from motion_ie import dgfile
from balance import PLANS
BOUNDS=WORK/'bounds';BOUNDS.mkdir(exist_ok=True)
PROOFS=WORK/'proofs';PROOFS.mkdir(exist_ok=True)
def hasdg(t,n):
    return all('dg' in get(t,n,f) or all(dgfile(n,t,f,bg).is_file() for bg in ['sphere','empty']) for f in FOUR)
def profile(t,n,f,bg,motion):
    a=get(t,n,f)
    suffix='8' if bg=='sphere' else ''
    inp=dict(z=a['z'+suffix],z0=a['z'],W=.5*AMP/h.SIG*a['dz'+suffix][:,jb.S,jb.T].T)
    if motion:
        inp['dz']=np.stack([a['dg'+p] if 'dg' in a else np.load(dgfile(n,t,f,b))['dg']
                            for p,b in [('', 'empty'),('8','sphere')]])
        assert inp['dz'].shape==(2,48,12,12)
    return inp
def scan(t,bg,motion):
    prefix=BOUNDS/f'{t}_{bg}'
    dest=prefix.with_suffix('.json')
    if dest.exists():
        a=read(dest)
        if len(a)>1 or not motion:return a
    t0=d.clock();ops={};F=np.zeros((632,632))
    for f in FOUR:
        inp=profile(t,'S1',f,bg,motion)
        k=198 if motion else 78
        M=np.empty((6561,10,k),complex)
        for i in range(0,len(M),120):
            sl=slice(i,i+120)
            M[sl]=(jb.raw if motion else known_matrix)(f,inp,h.CODES[sl])
        T=la.block_diag(inp['W'],np.eye(120)) if motion else inp['W']
        m=M.reshape(-1,k)
        F[:T.shape[1],:T.shape[1]]+=(20./6561)*(T.conj().T@(m.conj().T@m)@T).real
        ops[f]=M,inp
    F=(F+F.T)*.5
    # Select the trace projector from a uniform mixture. Recheck the whole
    # action table with a separately factorised tail for the winning cut.
    cert=[]
    for lam in ([-1.,0.,3.] if motion else [-1.]):
        V=F[512:,512:];x=np.zeros((120,512));prior=max(0,lam)
        if lam>=0:
            val,U=la.eigh(V)
            ix=val+lam>(val[-1]+lam)*1.e-11
            x=-(U[:,ix]/(val[ix]+lam))@(U[:,ix].T@F[512:,:512])
        U=np.vstack([np.eye(512),x]);A=U.T@F@U+prior*x.T@x
        C=la.eigh((A+A.T)*.5)[1][:,::-1]
        ranks=np.arange(12,101);lo,hi=ranks[[0,-1]];C=C[:,:hi]
        def vtail(H):
            extra=la.norm(H-H@C@C.T)**2
            return extra+np.r_[np.sum(abs(H@C[:,lo:])**2,axis=0)[::-1].cumsum()[::-1],0.]
        extras=prior*vtail(x)
        scores=[]
        for f,(M,inp) in ops.items():
            W=np.vstack([inp['W'],x]) if motion and lam>=0 else inp['W']
            J=M[:,:,:len(W)]
            R=W-(W@C)@C.T
            L=la.qr(R.conj().T,mode='r')[0][:len(W)].conj().T
            B=np.c_[W@C[:,lo:],L]
            q=np.empty((len(J),len(ranks)))
            for i in range(0,len(J),160):
                y=np.sum(abs(J[i:i+160]@B)**2,axis=1)
                y[:,hi-lo]=np.sum(y[:,hi-lo:],axis=1)
                q[i:i+160]=y[:,:hi-lo+1][:,::-1].cumsum(1)[:,::-1]
            scores.append(q.max(0))
        choices=ranks+20*np.sum(scores,axis=0)+extras
        take=choices.argmin()
        cut=int(ranks[take]);P=C[:,:cut]
        costs=[];err=la.norm(P.T@P-np.eye(cut))
        for f,(M,inp) in ops.items():
            W=np.vstack([inp['W'],x]) if motion and lam>=0 else inp['W']
            R=W-W@P@P.T; Q=la.qr(R.conj().T,mode='r')[0][:len(W)].conj().T
            cost=np.concatenate([np.sum(abs(z@Q)**2,axis=(1,2)) for z in np.array_split(M[:,:,:len(W)],60)])
            j=np.argmax(cost)
            Z=(jb.raw if motion else known_matrix)(f,inp,h.CODES[j:j+1])[0]
            J=Z[:,:78]@inp['W']
            if motion:J+=Z[:,78:]@x
            err=max(err,abs(la.norm(J-J@P@P.T)**2-cost[j]))
            costs.append(cost)
        bound=cut+prior*la.norm(x-(x@P)@P.T)**2+20*np.sum(np.max(costs,axis=1))
        assert max(abs(bound-choices[take]),err)<1.e-6
        mode={-1:'known',0:'removed',3:'soft'}[lam]
        safe(BOUNDS/f'{t}_{bg}_{mode}.npz',P=P,X=x,costs=costs,cuts=ranks,bounds=choices,prior=prior)
        cert.append(dict(solver=t,background=bg,assembly=mode,states=26244,cut=cut,extra=extras[take],
                 **{f'max{k}':max(c) for k,c in enumerate(costs)},**{f'arg{k}':int(np.argmax(c)) for k,c in enumerate(costs)},
                 bound=float(bound),cap=int(np.floor(bound+1e-6)),check=err,**d.runtime(t0)))
        print(t,bg,mode,bound,err,flush=True)
    d.dump(dest,cert)
    return cert
def assess(t,info,n,bg,motion):
    name=info['plan']
    path=PROOFS/f'{t}_{name}_{n}_{bg}.json'
    if path.exists():
        rows=read(path)
        if len(rows)>1 or not motion:return rows
    A=[];B=[]
    for f in FOUR:
        p=info['series'][fmt(f)][n];ids=np.array(p['indices']);w=np.array(p['weights'])
        a=get(t,n,f)
        suf='8' if bg=='sphere' else ''
        inp=profile(t,n,f,bg,motion)
        m=h.CODES[ids]
        I=h.drive(inp['z'],*h.states(f,m))[1]
        J=jac(a['dz'+suf],I)*(AMP/h.SIG)*np.repeat(np.sqrt(w),10)[:,None]
        A.append(J)
        if motion:
            code=jb.raw(f,inp,m)*np.sqrt(w)[:,None,None]
            assert rel(code[:,:,:78].reshape(-1,78)@inp['W'],J)<1.e-8
            B.append(code[:,:,78:].reshape(-1,120))
    A=d.real(np.vstack(A));stats=[];values={}
    if B:
        B=d.real(np.vstack(B));U,b,V=la.svd(B,full_matrices=False)
    for how in (['known','removed','soft'] if motion else ['known']):
        X=A;pr=0
        if how!='known':
            # For S2 additionally remove ALL 120 left vectors, even when
            # small, hence harmless for a lower bound on its information.
            good=b>b[0]*1e-6
            mask=np.ones(len(b),bool) if n=='S2' else good
            weight=mask if how=='removed' else 1.-1./np.sqrt(1.+b*b/3.)
            X=A-(U*weight)@(U.T@A);pr=int(np.sum(mask))
        features,s,o=curves(X);q=features['rank']
        values[how]=s;values[how+'_odd']=o
        stats.append(dict(plan=name,solver=t,layout=n,background=bg,assembly=how,
                          projected=pr,min_relative=(b[-1]/b[0] if motion else ''),**features,
                          last=s[q-1],next=s[q]))
    d.dump(path,stats);safe(path.with_suffix('.npz'),**values)
    return stats
def run(names):
    for t in names:
        if not has(t,True):continue
        dg=all(hasdg(t,n) for n in ARP)
        plans=[a for a in [read(p) for p in PLANS.glob('*.json')] if a['complete'] and t in a['solvers']]
        if not plans:continue
        for bg in ('sphere','empty'):
            motion=dg and bg=='sphere'
            scan(t,bg,motion)
            for a in plans:
                for n in ARP:assess(t,a,n,bg,motion)
    gather()
def gather():
    upper=sum([read(p) for p in sorted(BOUNDS.glob('*.json'))],[])
    q=sum([read(p) for p in sorted(PROOFS.glob('*.json'))],[])
    pairs=[]
    for x in q:
        if x['layout']!='S2':continue
        y=[u for u in upper if u['solver']==x['solver'] and u['background']==x['background'] and
                (u['assembly']==x['assembly'] or (x['assembly']=='removed' and u['assembly'] in ('known','soft')) or (x['assembly']=='soft' and u['assembly']=='known'))]
        a=min(y,key=lambda v:v['bound'])
        s=np.load(PROOFS/f"{x['solver']}_{x['plan']}_S2_{x['background']}.npz")[x['assembly']]
        pairs.append(dict(plan=x['plan'],solver=x['solver'],background=x['background'],assembly=x['assembly'],used=a['assembly'],
          upper=a['bound'],cap=a['cap'],rank=x['rank'],odd=x['odd'],margin=x['rank']-a['cap'],sigma_next=s[a['cap']],last=x['last'],next=x['next']))
    if pairs:
        record('bounds.csv',upper);record('achieved.csv',q);record('strict.csv',pairs)
if __name__=='__main__':run(sys.argv[1:])
