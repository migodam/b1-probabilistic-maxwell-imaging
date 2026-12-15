"""Controlled metal tests with the archived Galerkin kernel. External dielectric
unknowns are eliminated first to reuse one exact operator over port/ESR variations."""
from core import *
from fast import crosslib
import ctypes as ct
rwg=d.rwg
# panel(u,v) of archived design() alternates its diagonals, the FE foil
# has constant diagonals for positive longitudinal coordinate.
def make(n,nw,ns,width,aligned):
    g=geo(n);m,b,w=d.structure(g,nw,ns,width=width)
    if not aligned:return m,b,w
    faces=m.faces.copy()
    for k in range(12):
        offset=w+2*ns*width*k
        for i,j in product(range(ns),range(width)):
            main=i>=ns//2 if n=='S1' else True
            t=offset+2*(i*width+j)
            if (i+j)%2==0 and not main:
                (l,r,h),(ll,hh,p)=faces[t:t+2]
                assert l==ll and h==hh
                faces[t:t+2]=[(l,r,p),(r,h,p)]
            elif (i+j)%2==1 and main:
                (l,r,p),(rr,h,pp)=faces[t:t+2]
                assert r==rr and p==pp
                faces[t:t+2]=[(l,r,h),(l,h,p)]
    new=rwg.Mesh(m.vertices,faces)
    q=np.zeros((len(new.edges),12));by={tuple(e):i for i,e in enumerate(new.edges)}
    for a,k in zip(*np.where(b!=0)):
        i=by[tuple(m.edges[a])]
        v=d.stations(g)[1][k]
        q[i,k]=np.sign((new.centers[new.minus[i]]-new.centers[new.plus[i]])@v)
    assert (np.sum(abs(q),axis=0)==width).all()
    return new,q,w
def part(m,sl):
    ids,rev=np.unique(m.faces[sl],return_inverse=True)
    return rwg.Mesh(m.vertices[ids],rev.reshape(-1,3))
def gap(m,n,ns,width,w,span):
    C,U,_=d.stations(geo(n));ans=np.zeros((len(m.edges),12))
    # Exact integral of affine RT0 times the unit-voltage axial field on
    # the centre band, clipping each face against both longitudinal planes.
    for k in range(12):
        u=U[k];c=C[k]
        for t in range(w+2*k*ns*width,w+2*(k+1)*ns*width):
            tri=m.vertices[m.faces[t]]
            if min((tri-c)@u)>=span/2 or max((tri-c)@u)<=-span/2:continue
            poly=list(tri)
            for sign in (-1.,1.):
                out=[]
                for x,y in zip(poly,poly[1:]+poly[:1]):
                    a=((x-c)@u)*sign-span/2; b=((y-c)@u)*sign-span/2
                    if a<=0:out.append(x)
                    if (a>0)!=(b>0):out.append((a*y-b*x)/(a-b))
                poly=out
            for i in range(1,len(poly)-1):
                a,b,h=poly[0],poly[i],poly[i+1]
                mid=(a+b+h)/3
                area=la.norm(np.cross(b-a,h-a))*.5
                for v,r in zip(tri,m.dof[t]):
                    if r:ans[abs(r)-1,k]+=np.sign(r)*(mid-v)@u*(area/(2*m.areas[t]*span))
    return ans
def matrix(m,w,nw,ns,width,f,order=6,hi=False):
    k=2*np.pi*f/3.;nt=2*ns*width
    wall=part(m,slice(w));strip=part(m,slice(w,w+nt))
    a,b=len(wall.edges),len(strip.edges)
    assert len(m.edges)==a+12*b
    Z=np.zeros((len(m.edges),)*2,complex)
    x,g=np.polynomial.legendre.leggauss(order)
    x=(x+1)/2;g=g/2
    crosslib().assemble(*rwg._base(m,k,d.ETA),order,x.ctypes.data,g.ctypes.data,int(hi),Z.ctypes.data,w,nt)
    Z+=Z.T
    Z[:a,:a]=rwg.impedance(wall,k,order=order,high=hi)
    T=rwg.impedance(strip,k,order=order,high=hi)
    for st in range(a,len(Z),b):Z[st:st+b,st:st+b]=T
    return Z,a,b,strip
@lru_cache(maxsize=2)
def volume(f,nv):
    k=2*np.pi*f/3.;x=d.ball(nv);p,h0=d.grid(nv)
    ids=np.flatnonzero(x>0)
    src=p[ids]
    dst=p if nv==8 else src
    keep=(3*ids[:,None]+np.arange(3)[None,:]).ravel() if nv==8 else np.arange(len(ids)*3)
    # Repeated grid displacements. Same volume cell polarizability as the parent.
    gidx=np.indices((nv,)*3).reshape(3,-1).T;scale=np.array([(2*nv-1)**2,2*nv-1,1])
    off=gidx@scale
    r=(np.indices((2*nv-1,)*3).reshape(3,-1).T-nv+1)*h0
    kern=d.dyad(r,k)*h0**3;origin=(nv-1)*scale.sum()
    a=k*h0*(3/(4*np.pi))**(1/3)
    kern[origin]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(k*h0)**3/(6*np.pi))
    G=kern[origin+(off if nv==8 else off[ids])[:,None]-off[ids][None,:]].transpose(0,2,1,3).reshape(3*len(dst),-1)
    tx=np.repeat(x[ids],3)
    V=-G[keep].copy()
    V.flat[::len(V)+1]+=1./tx
    return dst,h0,keep,la.lu_factor(V,overwrite_a=True),G
def coupled(m,f,nv):
    p,h0,keep,lu,G=volume(f,nv)
    k=2*np.pi*f/3.;q=1j*k/d.ETA
    F=rwg.field(m,k,p).reshape(3*len(p),-1)*h0**1.5
    pol=la.lu_solve(lu,F[keep])
    X=q*F[keep].T@pol
    assert rel(X,X.T)<1e-10
    return X,F,G,pol
def drive(Z,B):
    j=la.solve(Z,B,assume_a='sym',check_finite=False)
    z=la.inv(B.T@j);i=j@z
    err=rel(Z@i,B@z)
    assert max(err,rel(z,z.T),rel(B.T@i,np.eye(12)))<5e-8
    return z,i,err
def unit(vid,n,f,Z,B,a,b,Ms,rs,mat):
    t0=d.clock();q=2j*np.pi*f/(3*d.ETA)
    z,i,e=drive(Z,B)
    def diss(i):
        sheet=i[a:].conj().T@Ms[a:,a:]@i[a:]*d.RS
        wall=i[:a].conj().T@Ms[:a,:a]@i[:a]*rs
        return np.stack([np.diag(z.real),np.diag(wall).real,np.diag(sheet).real,np.diag(z.real-wall-sheet).real])
    loss=diss(i)
    assert np.min(la.eigvalsh(z.real))>-1e-6
    if mat is None:return dict(z=z,loss=loss,B=B[a:a+b,0],check=e)
    X,F,G,pol=mat;zb,j,err=drive(Z-X,B)
    y=dict(z16=zb,check16=err) if len(F)!=1536 else {}
    if len(F)==1536:
        E=F@i;V=F@j+G@(pol@j)
        def deriv(E):return -q*np.einsum('tki,tkj->tij',E.reshape(512,3,12),E.reshape(512,3,12))
        cross=rel(zb-z,-q*E.T@(np.repeat(d.ball(8),3)[:,None]*V))
        assert cross<2e-8
        y=dict(z=z,z8=zb,loss=loss,B=B[a:a+b,0],dz=deriv(E),dz8=deriv(V),check=max(err,e,cross))
    return y
# Each group shares walls, strip shape and volume factors. No model fitting.
groups={
 'origin':(8,14,2,False,['RWG','Rgap','Rpec','Rquad']),
 'foil':(8,14,2,True,['Match','Mgap','Mpec','Mquad','Mstrip','Mwall']),
 'mesh6':(6,14,2,True,['Wall6']),
 'mesh10':(10,14,2,True,['Wall10','W10pec']),
 'mesh12':(12,14,2,True,['Wall12']),
 'foil10':(8,10,1,True,['Strip10']),
 'foil18':(8,18,3,True,['Strip18']),
 'foil22':(8,22,4,True,['Strip22'])}
def solve(job):
    group,n,f,need16=job
    nw,ns,width,aligned,tags=groups[group];t0=d.clock()
    def need(t):
        p=srcpath(t,n,f)
        return not p.exists() or (t in need16 and 'z16' not in np.load(p).files)
    which=[k for k in tags if need(k)]
    if not which:return
    m,B,w=make(n,nw,ns,width,aligned)
    M=rwg.mass(m)
    Z,a,b,strip=matrix(m,w,nw,ns,width,f)
    B2=gap(m,n,ns,width,w,.30/14)
    if group in ('origin','foil'):
        T=d.clock()
        hi=rwg.impedance(strip,2*np.pi*f/3.,order=12,high=True)
        ref=Z[a:a+b,a:a+b]
        Q=rwg.impedance(part(m,slice(w)),2*np.pi*f/3.,order=8,high=False)
        gerr=rel(hi,ref);werr=rel(Q,Z[:a,:a])
    else:gerr=werr=0.
    def settings(tag):
        s=0. if tag in ['Rpec','Mpec','W10pec'] else d.RS
        _Z=Z+d.RS*M
        _Z[:a,:a]+=(s-d.RS)*M[:a,:a]
        if tag in ['Mstrip','Mquad','Rquad']:
            for st in range(a,len(Z),b):_Z[st:st+b,st:st+b]=hi+d.RS*M[st:st+b,st:st+b]
        if tag in ['Mwall','Mquad','Rquad']:_Z[:a,:a]=Q+s*M[:a,:a]
        return _Z,(B2 if tag in ['Mgap','Rgap'] else B),s
    t1=d.runtime(t0)
    todo={}
    for nn in (8,16):
        work=[u for u in which if (u in need16 or nn==8)]
        if not work:continue
        mat=coupled(m,f,nn)
        for tag in work:
            z,p,s=settings(tag)
            payload=unit(tag,n,f,z,p,a,b,M,s,mat)
            if nn==8:todo[tag]=payload
            else:todo[tag].update(payload)
            del z,p
        del mat
    for tag,item in todo.items():
        info=dict(nw=nw,ns=ns,width=width,group=group,layout=n,GHz=f,metal_edges=len(M),
               wall=a,strip=b,assembly_sec=t1['sec'],strip_quadrature=gerr,wall_quadrature=werr,**d.runtime(t0))
        safe(srcpath(tag,n,f),**item,meta=json.dumps(info))
    return group,n,f,' '.join(which),d.runtime(t0)
def jobs(gg):
    return [(g,n,f,('RWG','Match','Mgap','Mpec','Wall10','Wall12','Strip18','Mquad')) for g in gg for n,f in product(ARP,(3.5,3.,2.7,3.15))]
if __name__=='__main__':
    crosslib()
    if sys.argv[1]=='test':
        for g in sys.argv[2:]:print(solve((g,'S2',3.5,('RWG','Match','Mgap','Mpec','Mquad'))),flush=True)
    else:pool(solve,jobs(sys.argv[2:] or list(groups)),sys.argv[1])
