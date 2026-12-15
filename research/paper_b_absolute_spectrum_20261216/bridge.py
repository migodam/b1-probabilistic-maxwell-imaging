"""Independent local reactances, matched orientation, and exact reciprocal splitting."""
from integral import *
sys.path.insert(0,str(ROOT/'fem'))
from reaction import Strip
import em_fem as fe
import pymetis
import scipy.sparse as sp
from types import SimpleNamespace
SOL=WORK/'fem';DIR=WORK/'bridge';DIR.mkdir(exist_ok=True)
def align(n,ns=14,nw=2,alt=False):
    half=n=='S1'
    m,B,w=make(n,2,ns,nw,not alt)
    A=part(m,slice(w,w+2*ns*nw))
    na=len(A.edges);nn=(na+nw)//2 if half else na
    box=SimpleNamespace(alternate=alt,m=dict(ns=ns,nw=nw),half=half,nstrip=nn*12,B=np.zeros((nn*12,12)))
    # Determine the axial feed from macro-triangle incidence, then verify both masks.
    i,j=np.indices((ns//2 if half else ns,nw)).reshape(2,-1)
    ids=i*(nw+1)+j
    s=np.stack((ids,ids+nw+1,ids+nw+2,ids+1),axis=1)
    tri=s[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
    ends=np.stack((np.roll(tri,1,1),np.roll(tri,-1,1)),axis=2).reshape(-1,2)
    keys,count=np.unique(np.sort(ends,axis=1),return_counts=True,axis=0)
    mid=np.all(keys//(nw+1)==(0 if half else ns//2),axis=1)
    box.B[:,0]=np.tile(mid[(count==2)|(mid & half)],12)
    strip=Strip(box)
    ctr,u,v=(q[0] for q in d.stations(geo(n)))
    pts=A.vertices[A.faces]
    coord=(pts-ctr)@np.stack((u,v),axis=1)
    P=np.zeros((na,nn))
    for t,q in enumerate(coord):
        sign=-1 if half and q[:,0].mean()<0 else 1
        q=q*[sign,1]
        idx=np.argmin(la.norm(strip.tri.mean(1)-q.mean(0),axis=1))
        for r,pt in enumerate(q):
            j=np.argmin(la.norm(strip.tri[idx]-pt,axis=1))
            assert la.norm(pt-strip.tri[idx,j])<1.e-12
            v=A.dof[t,r];H=strip.H[idx,j]
            if not v:
                assert la.norm(H)==0
                continue
            row=abs(v)-1
            dst=H*np.sign(v)*sign
            assert not np.any(P[row]) or np.array_equal(P[row],dst)
            P[row]=dst
    assert np.all(np.sum(abs(P),axis=1)==1)
    i=len(m.edges)-na*12
    line=B[i:i+na,0];band=gap(m,n,ns,nw,w,.3/14)[i:i+na,0]
    assert rel(P.T@line,strip.feed)<1e-12 and rel(P.T@band,strip.wide)<1e-12
    return A,P,strip,line,band
def isolated(job):
    n,ns,nw,*other=job
    alt=bool(other);t=d.clock();A,P,strip,line,band=align(n,ns,nw,alt);out=[]
    half=1+(n=='S1')
    key='A2' if alt else ('D2' if ns==14 else 'D3')
    q=load(SOL/'local'/f'{n}_{key}.npz')
    assert np.max(abs(q['wide']-P.T@band))<1.e-12
    mass=rwg.mass(A)
    for j,f in enumerate(FOUR):
        Z=rwg.impedance(A,f*2*np.pi/3.,order=6)
        X=P.T@Z.imag@P/half
        y=q['continuous'][j]
        shadow=dict(local_error=rel(y,X),local_max=np.max(abs(y-X)),line_error=rel(P.T@line,strip.feed),band_error=rel(P.T@band,strip.wide))
        a=P.T@(Z+d.RS*mass)@P/half
        for k in (['A2','A5','A6','A7'] if alt else [key]+(['D2r','D4','D5','D6','D7'] if ns==14 else [])):
            if not (SOL/'local'/f'{n}_{k}.npz').exists():continue
            data=load(SOL/'local'/f'{n}_{k}.npz')
            for feed,b in [('line',line),('band',band)]:
                rhs=P.T@b
                def response(a):
                    return half/(rhs@la.solve(a,rhs,assume_a='sym'))
                z0=response(a)
                for r in range(12):
                    v=data['discrete'][j,r]
                    s=data['static'][j,r]
                    z1=response(a.real+1j*v);z2=response(a.real+1j*(v+s));z3=response(a.real+1j*y)
                    out.append(dict(layout=n,level=k,strip=r+1,GHz=f,feed=feed,ns=ns,nw=nw,**shadow,ref_R=z0.real,ref_X=z0.imag,
                              raw_X=z1.imag,static_X=z2.imag,dynamic_X=z3.imag,raw_error=abs(z1-z0),static_error=abs(z2-z0),dynamic_error=abs(z3-z0)))
    return out
def sweep(job):
    ns,nw=job
    A,P,st,b,g=align('S2',ns,nw);M=d.RS*rwg.mass(A)
    out=[]
    for f in FOUR:
        Z=rwg.impedance(A,f*2*np.pi/3.,order=6)+M
        for nm,rhs in [('line',b),('band',g)]:
            i=la.solve(Z,rhs,assume_a='sym')
            z=1/(rhs@i);i*=z
            out.append(dict(ns=ns,nw=nw,dof=len(Z),GHz=f,feed=nm,R=z.real,X=z.imag,film=float((i.conj()@M@i).real)))
    return out
def fields(n,l):
    return fe.System(n,'L'+l,mesh=load(SOL/'mesh'/f'{n}_D{l}.npz') if l in ['4','5','6','7'] else None)
def source(a):
    H=a.K+a.M+a.G;g=H.astype(bool)
    g.setdiag(False);g.eliminate_zeros();g=g.maximum(g.T).tocsr();g.sort_indices()
    return np.array(pymetis.nested_dissection(pymetis.CSRAdjacency(g.indptr,g.indices),options=pymetis.Options(seed=154))[0])
def apply(a,f,bg,p,I):
    x=d.ball(8) if bg else np.zeros(512)
    A=a.assemble(stamp(f),x)[:a.nd,:a.nd]
    lu=sp.linalg.splu(A[p][:,p].tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    T=a.T[p];out=[]
    for r in range(0,12,2):
        J=la.block_diag(*I[r:r+2])
        U=T[:,r*len(I[0]):(r+2)*len(I[0])]
        y=lu.solve(np.asfortranarray(U@J))
        out.extend([C[:,j*12:(j+1)*12] for j,C in enumerate(np.split(U.T@y,2))])
    return np.array(out)
def refop(n,f,bg):
    dest=DIR/f'integral_{n}_{stamp(f)}_{bg}.npz'
    if dest.exists():return load(dest)
    m,B,w=make(n,8,14,2,True);Z,a,b,_=matrix(m,w,8,14,2,f)
    Z+=d.RS*rwg.mass(m)
    if bg:Z-=coupled(m,f,8)[0]
    K=Z[a:,a:]-Z[a:,:a]@la.solve(Z[:a,:a],Z[:a,a:],assume_a='sym')
    # Only full surface unknowns are solved here. Reduce to even axial parity afterwards.
    z,I,e=drive(K,B[a:])
    assert rel(z,get('Match',n,f)['z8' if bg else 'z'])<1.e-9
    _,P,strip,b0,g=align(n)
    p=P.shape[0]
    J=(P.T@I.reshape(12,p,12))/np.sum(P**2,axis=0)[None,:,None]
    assert rel(P@J,I.reshape(12,p,12))<1e-8
    D=P.T@np.stack([K[r*p:(r+1)*p,r*p:(r+1)*p] for r in range(12)])@P
    assert rel(np.stack([b0 for _ in range(12)]).T,P@np.tile(strip.feed[:,None],12))<1.e-10
    safe(dest,z=z,I=J,D=D)
    return dict(z=z,I=J,D=D)
def split(job):
    n,l=job
    dest=DIR/f'{n}_D{l}.json'
    if dest.exists():return read(dest)
    t=d.clock();a=fields(n,l);p=source(a);q=load(SOL/'local'/f'{n}_D{l}.npz')
    block=a.nstrip//12
    R=a.R[:block,:block].toarray()
    fac=2 if a.half else 1
    rows=[]
    for bg,f in product([0,1],FOUR):
        start=d.clock()
        g=refop(n,f,bg)
        tag='sphere' if bg else 'empty'
        t0=load(SOL/f'{n}_D{l}_{stamp(f)}_{tag}.npz')
        I=t0['current'].reshape(12,block,12)
        single=apply(a,f,bg,p,I)
        corr=q['dynamic'][FOUR.index(f)]
        K=single+R@I+1j*corr@I
        self_reac=(g['I'].transpose(0,2,1)@(fac*K-g['D']@I)).sum(0)
        delta=t0['z']-g['z']
        mutual=delta-self_reac
        lds,route=h.states(f,plan(n,f)[0])
        s0,i0=h.drive(g['z'],lds,route)
        s1,i1=h.drive(t0['z'],lds,route)
        def recv(A):return .5*i0.swapaxes(1,2)@A@i1
        assert rel(recv(self_reac)+recv(mutual),s1-s0)<1.e-8
        def stats(x,y):
            return [la.norm(x),la.norm(y),la.norm(x-y),np.vdot(x,y).real/la.norm(x)**2]
        row=dict(layout=n,level='D'+l,background=tag,GHz=f,**d.runtime(start))
        for name,x,y in [('Z',delta,self_reac),('active',s1-s0,recv(self_reac))]:
            row.update(zip([name+'_'+k for k in ('diff','self','mutual','fraction')],stats(x,y)))
        safe(DIR/f'{n}_D{l}_{stamp(f)}_{tag}.npz',delta=delta,self_reaction=self_reac,other=mutual)
        print(n,l,tag,f,round(row['Z_fraction'],3),round(row['active_fraction'],3),d.runtime(t),flush=True)
        rows.append(row)
    d.dump(dest,rows)
    return rows
def run(which):
    if 'local' in which:
        with get_context('spawn').Pool(2) as p:
            r=p.map(isolated,product(ARP,[14],[2]))+p.map(isolated,product(ARP,[18],[3]))
            r+=p.map(isolated,product(ARP,[14],[2],['A']))
            record('strip_reaction.csv',sum(r,[]))
            r=p.map(sweep,[(10,1),(14,2),(18,3),(22,4),(26,4),(30,5),(36,6),(42,7),(50,8)])
            record('free_strip.csv',sum(r,[]))
    r=[]
    for l in which:
        if l=='local':continue
        for n in ARP:r+=split((n,l))
    if r:record('reaction_split.csv',r)
if __name__=='__main__':run(sys.argv[1:])
