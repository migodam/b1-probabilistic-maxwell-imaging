"""Independent circuit and Bernstein replay. Set --all for the exhaustive discrete rescan."""
import csv,sys,json
import scipy
from certify import *
import continuum as cc
def readcsv(name):
    return list(csv.DictReader((OUT/name).open()))
def tags(name):
    return {r['tag']:r for r in readcsv(name)}
def programs(op,ix):
    b=op.t
    z=np.repeat(op.z[None],len(ix),axis=0)
    pots=h.components(op.f)
    if b.L==2:pots=pots[[0,2]]
    if b.L==4:pots=np.insert(pots,1,(pots[0]+pots[1])/2)
    z[:,op.act,op.act]+=50+h.tune(op.f)
    dig=np.stack(np.unravel_index(ix,(b.L,)*(b.m-b.a)),1)
    z[:,op.hid,op.hid]+=pots[dig]
    cur=np.linalg.inv(z)[:,:,op.act]*np.sqrt(200.)
    return cur
def direct(op,ix):
    I=programs(op,ix)
    E=(op.e[None]@I).reshape(len(I),N**3,3,op.t.a)
    H=np.einsum('nkdi,nkdj->nijk',E,E,optimize=True)
    return -.5*op.q*scale*H[:,op.i,op.j,:].reshape(-1,N**3)
def packed(op):
    m=op.t.m
    for first in range(0,op.t.count,512):
        ids=np.arange(first,min(op.t.count,first+512))
        I=programs(op,ids).transpose(0,2,1)
        raw=np.einsum('niu,niv->niuv',I[:,op.i],I[:,op.j],optimize=True)
        gram=raw+raw.transpose(0,1,3,2)
        gram[:,:,np.arange(m),np.arange(m)]*=.5
        yield gram[:,:,op.r,op.s].transpose(1,2,0).copy().transpose(2,0,1)
def material_matrix(op):
    # Same circuit, computed by inversion instead of batched solve.
    S=np.zeros((len(op.r),)*2,complex)
    for m in packed(op):
        u=np.ascontiguousarray(m.reshape(-1,len(op.r)))
        S+=adj(u)@u
    return op.t.K/op.t.count*(adj(op.W)@S@op.W).real
def rescan(ops,proof,row):
    t=ops[0].t
    S=sum(material_matrix(op) for op in ops)
    assert np.count_nonzero(la.eigvalsh(S)>=1)==int(row['uniform'])
    if row['best']=='cut':
        _,V=eig(S);U=V[:,:int(row['k'])]
        D=U@U.T
    elif row['best']=='mix':
        D=np.zeros_like(S)
        ext=proof['extremes']
        for j in range(20):
            lam,U=projector(S)
            D+=(j+1)/210*(U@U.T)
            A=d.real(np.vstack([direct(op,[p]) for op,p in zip(ops,ext[:,j])]))
            S=S+(t.K*A.T@A-S)/(j+6)
    else:
        D=np.load(P/'modal/data'/('S1_'+row['best']+'.npz'))['D']
    if row['best']!='cut':D=(D+np.eye(N**3)*1.e-10)/(1+2.e-10)
    lo,hi=la.eigvalsh(D)[[0,-1]]
    assert lo>-1.e-9 and hi<1+1.e-9
    U=np.trace(D);maxdiff=0.
    for op,expected in zip(ops,proof['maxima']):
        W=op.W
        K=(W-W@D)@adj(W)
        v=0.
        for m in packed(op):
            block=np.ascontiguousarray(m)
            score=((block@K)*block.conj()).real.sum((1,2))
            v=max(v,max(score))
        maxdiff=max(maxdiff,abs(v-expected));U+=t.K*v
    assert abs(U-float(row['raw']))<1.e-4 and int(np.floor(U+1.e-5))==int(row['upper']),(row['tag'],U,row['raw'])
    return U,maxdiff
def schedules():
    checks={}
    from match import TRIALS
    sch=json.loads((OUT/'schedules.json').read_text())
    rr=[]
    for t,arm in product(TRIALS,'ST'):
        tag=t.name+'_'+arm
        for name in ['pair','joint']:
            plan=sch[name+'_'+tag]
            if len(plan)!=4:continue
            blocks=[]
            for el in plan:
                f=el['f'];op=State(t,arm,f)
                with np.load(OUT/f'ball_{tag}_{round(1000*f)}.npz') as a:z,zb=a['z'],a['zb']
                w=np.array(el['w']);ids=np.array(el['ids'])
                assert w.min()>=.035-1.e-8 and w.max()<=10+1.e-8 and len(set(ids))==20
                assert abs(sum(w)-20)<1.e-8
                target=np.array(el['target']);first=h.first(z,f,h.CODES[ids])
                b=programs(op,ids)
                op.z=zb;c=programs(op,ids);op.z=z
                diff=np.sqrt(50.)*(b-c)[:,op.act]
                p=np.stack([(abs(first)**2).mean((1,2)),(abs(diff[:,op.i,op.j])**2).mean(1)],axis=1)
                rr.append(np.max(abs(10*np.log10((w/20@p)/target))))
                blocks.append(np.repeat(np.sqrt(w),10)[:,None]*direct(op,ids))
            sv=la.svdvals(d.real(np.vstack(blocks)))
            with np.load(OUT/(name+'_'+tag+'.npz')) as a:
                assert np.max(abs(sv-a['s']))<1.e-7
            checks[name+'_'+tag]=int((sv>=1).sum())
    return max(rr),checks
def continuous():
    out=[]
    for arm in 'ST':
        op=State(Trial('replay',m=8,L=7,fs=(3.15,)),arm,3.15)
        with np.load(OUT/('continuous_'+arm+'.npz')) as z:
            n,d0=[np.array([int(x) for x in z[k]],object).reshape((5,)*4) for k in ('N','D')]
            V=z['U'];milli=int(z['milli'])
        leaves,depth,err=cc.verify(op,V,n,d0,milli)
        out.append(dict(arm=arm,ceiling=milli//1000,leaves=leaves,max_depth=depth,max_energy_error=err))
    return out
def binary():
    from lower import sylvester
    op=State(Trial('binary',m=8,L=2,fs=(3.15,)),'T',3.15)
    A=np.sqrt(5.)*d.real(direct(op,np.arange(16)))
    with np.load(OUT/'binary_lower.npz') as z:
        V=z['U'];C=np.array([int(x) for x in z['C'].ravel()],object).reshape(z['C'].shape)
    width=V.shape[1]
    length=sylvester(C)
    err=la.norm((A@V).T@(A@V)-V.T@V-np.array(C,float)*2**(-40))
    assert err<1.e-6 and width==len(length)
    return dict(width=width,mismatch=err)
def issue():
    # A minimal diagnostic for the first, discarded Cholesky-factor attempt.
    D=np.load(P/'modal/data/S1_dual.npz')['D'];I=np.eye(len(D))
    M=I-(D+1.e-10*I)/(1+2.e-10)
    L=la.cholesky(M,lower=True);Y=np.linalg.cholesky(M)
    return dict(numpy=np.__version__,scipy=scipy.__version__,numpy_error=la.norm(M-Y@Y.T),
                scipy_error=la.norm(M-L@L.T),scipy_upper=la.norm(np.triu(L,1)),
                explicit_tril=la.norm(M-np.tril(L)@np.tril(L).T))
def audit(full=False):
    rows=tags('intervals.csv');assert len(rows)==len(grid())*2
    st=d.clock();scans=[];errors=[]
    for t,arm in product(grid(),'ST'):
        tg=t.name+'_'+arm
        ops=[State(t,arm,f) for f in t.fs]
        with np.load(OUT/('proof_'+tg+'.npz')) as z:
            A=d.real(np.vstack([direct(op,i) for op,i in zip(ops,z['extremes'])]))*np.sqrt(t.K/20)
            s=la.svdvals(A)
            errors.append(la.norm(s-z['design_sv']))
            assert (s>=1.).sum()==int(rows[tg]['design20'])
            if full:
                start=d.clock()
                U,e=rescan(ops,z,rows[tg])
                scans.append(dict(tag=tg,raw=U,max_shift=e,**d.runtime(start)))
                print(tg,U,e,flush=True)
    assert max(errors)<1.e-6
    if full:d.table(OUT/'rescanned.csv',scans)
    err,matched=schedules()
    assert err<1.e-7
    summary=dict(contracts=len(rows),design_spectrum_error=max(errors),echo_db=err,
                 matched=matched,continuous=continuous(),binary=binary(),factor=issue(),**d.runtime(st))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if full:d.dump(OUT/'audit.json',summary)
if __name__=='__main__':audit('--all' in sys.argv)
