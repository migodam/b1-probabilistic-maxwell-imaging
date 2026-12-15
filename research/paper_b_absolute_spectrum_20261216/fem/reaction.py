"""Independent finite-strip reactance on the prior body-fitted tetrahedra."""
from pathlib import Path
import os,sys,ctypes as ct,subprocess,shlex
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV='paper_b_observability_p0p1_validation_20261216'
SRC=Path(os.getenv("FEM_SOURCE",ROOT/'research'/PREV/'em'))
if os.getenv('PB_BASE_DATA'):
    os.environ.setdefault('PB_EM_STORE',str(Path(os.environ['PB_BASE_DATA'])/'em'))
WORK=Path(os.getenv('PB_ABSOLUTE',ROOT/'.artifacts'/HERE.parent.name))
OUT=Path(os.getenv('FEM_OUT',WORK/'fem')).resolve()
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(SRC))
import em_fem as fe, em_tangent as et, em_volume as ev
from em_base import np,ETA,TONES,RS,start,timer,load,save,sheet,rel,json
import scipy.sparse as sp
from numpy.linalg import norm
from functools import lru_cache
K=2*np.pi*np.asarray(TONES)/3000.
def outpath(n,level,f,bg):return OUT/f'{n}_{level}_{f}_{bg}.npz'
def correction_path(n,level,suffix=''):return OUT/'local'/f'{n}_{level}{suffix}.npz'
@lru_cache(None)
def lib():
    source=HERE/'reaction.cpp';binary=Path(os.getenv('FEM_BUILD',OUT/'local'))/'reaction.so'
    if not binary.is_file() or binary.stat().st_mtime<source.stat().st_mtime:
        binary.parent.mkdir(exist_ok=True,parents=True)
        tmp=binary.with_suffix(f'.{os.getpid()}.so')
        subprocess.run([*shlex.split(os.getenv('CXX','c++')),'-std=c++17','-O3','-fPIC','-shared',str(source),'-o',str(tmp)],check=True)
        tmp.replace(binary)
    dll=ct.CDLL(str(binary))
    v=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    dll.pairs.argtypes=[ct.c_int,v,v,ct.c_int,v,v,v,v];dll.pairs.restype=None
    dll.potentials.argtypes=[ct.c_int,ct.c_int,ct.c_int,v,v,v,v,v];dll.potentials.restype=None
    return dll

def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (1.+x)*.5,w*.5

def triangle(n):
    if n==0:
        a=.470142064105115;b=.101286507323456
        p=np.array([[1/3]*3,*[np.roll([x,x,1-2*x],j) for x in (a,b) for j in range(3)]])
        w=np.array([.225]+[.132394152788506]*3+[.125939180544827]*3)
        return p,w
    t,q=gauss(n);a,b=np.meshgrid(t,t)
    c=np.stack([a,(1-a)*b,(1-a)*(1-b)],axis=-1)
    return c.reshape(-1,3), (2*np.outer(q,q)*(1-a)).ravel()

class Strip:
    def __init__(self,a):
        ns,nw=int(a.m['ns']),int(a.m['nw']);half=a.half
        i,j=np.indices((ns//2 if half else ns,nw)).reshape(2,-1)
        ij=np.stack([i,j],axis=1)
        corners=np.stack([ij,ij+[1,0],ij+[1,1],ij+[0,1]],axis=1)
        alternate=getattr(a,'alternate',False)
        panels=corners[:,[[0,1,2],[0,2,3]]]
        if alternate:
            flip=(i+j+(ns//2 if half else 0))%2==1
            panels[flip]=corners[flip][:,[[0,1,3],[1,2,3]]]
        vertex=panels.reshape(-1,3,2)
        tri=vertex*[.30/ns,.024/nw]-[0 if half else .15,.012]
        self.tri=tri;self.half=half;self.area=.5*.30/ns*.024/nw
        self.n=nt=len(tri)
        i0,j0=np.indices((nt,3));xy=tri
        # Oriented unit normal flux on the edge opposite each listed corner.
        ids=vertex[:,:,0]*(nw+1)+vertex[:,:,1]
        v1=np.roll(ids,1,axis=1);v2=np.roll(ids,-1,axis=1)
        lo=np.minimum(v1,v2);hi=np.maximum(v1,v2)
        nv=(ns+1)*(nw+1)
        key,idx,count=np.unique(lo*nv+hi,return_inverse=True,return_counts=True)
        central=((key//nv)//(nw+1)==(0 if half else ns//2))&((key%nv)//(nw+1)==(0 if half else ns//2))
        keep=(count==2)|(central&half)
        dx=lo//(nw+1)-vertex[:,:,0];dy=lo%(nw+1)-vertex[:,:,1]
        signs=np.sign(dx*(hi%(nw+1)-lo%(nw+1))-dy*(hi//(nw+1)-lo//(nw+1)))
        ind=np.where(keep,np.cumsum(keep)-1,-1)[idx.reshape(nt,3)]
        H=np.zeros((nt,3,keep.sum()))
        m=ind>=0;H[i0[m],j0[m],ind[m]]=signs[m]
        Q=H.sum(axis=1)
        self.H=H;self.Q=Q;self.na=Q.shape[1];self.feed=central[keep].astype(float)
        self.anchor=(xy.transpose(0,2,1)@H)
        assert self.na*12==a.nstrip
        if not alternate:assert np.array_equal(np.tile(self.feed,12),a.B.sum(axis=1))
        assert np.array_equal(Q.sum(axis=0),-self.feed if half else np.zeros_like(self.feed))
        self.wide=self.band_feed(.30/(2*14))

    def band_feed(self,hw):
        # Integrate longitudinal current exactly over the clipped polygon of each triangle.
        out=np.zeros(self.na)
        for j,tri in enumerate(self.tri):
            poly=tri
            for sign in (1.,-1.):
                if not len(poly):break
                clipped=[]
                for a,b in zip(poly,np.roll(poly,-1,axis=0)):
                    if sign*a[0]<=hw:clipped.append(a)
                    if (sign*a[0]<=hw)!=(sign*b[0]<=hw):
                        clipped.append(a+(b-a)*(sign*hw-a[0])/(b[0]-a[0]))
                poly=np.array(clipped)
            for i in range(1,len(poly)-1):
                q=poly[[0,i,i+1]]
                area=abs(np.linalg.det(q[1:]-q[:1]))*.5
                out+=area*(q[:,0].mean()*self.Q[j]-self.anchor[j,0])/(2*self.area)
        out/=hw if self.half else 2*hw
        # The projected flux of a unit constant axial field across the central region.
        return out

    def exact(self,order=18):
        nt=self.n;ga,w=gauss(order)
        result=np.zeros((nt,nt,41))
        for sign in ([1,-1] if self.half else [1]):
            image=self.tri*[sign,1]
            A=np.empty_like(result)
            lib().pairs(nt,self.tri,image,order,ga,w,K,A)
            result+=sign*A
        total=result/(4*np.pi*self.area**2)
        P=total[:,:,-1];Q=self.Q;H=self.H.reshape(-1,self.na)
        static=Q.T@P@Q
        data=total[:,:,:40].reshape(nt,nt,4,10)
        C=Q.T@data[:,:,:,0].transpose(2,0,1)@Q
        G=data[:,:,:,1:].reshape(nt,nt,4,3,3).transpose(2,0,3,1,4).reshape(4,3*nt,3*nt)
        L=H.T@G@H*.25
        sym=lambda z:(z+z.swapaxes(-1,-2))*.5
        X=ETA*(K[:,None,None]*L-C/K[:,None,None])
        return dict(continuous=sym(X),charge=sym(C),magnetic=sym(L),electrostatic=sym(static),
                    pair_skew=rel(X,X.transpose(0,2,1)),pair_charge_skew=rel(C,C.transpose(0,2,1)),pair_vector_skew=rel(L,L.transpose(0,2,1)))

def field_space(n,l,branch='D'):
    mesh=load(OUT/'mesh'/f'{n}_D{l}.npz') if l in ('4','5','6','7') else None
    a=fe.System(n,'L'+l,mesh=mesh)
    if branch=='A':
        from overlay import replace
        replace(a)
    return a

def directions(a,r):
    g=a.m
    return g['ctr'][r],g['v'][r],g['w'][r]

def support(a,radius,r,strip,fixed=None):
    c,u,w=directions(a,r)
    dx=a.nodal-c
    dist=norm(dx-np.clip(dx@u,-.15,.15)[:,None]*u-np.clip(dx@w,-.012,.012)[:,None]*w,axis=1)
    mask=dist<radius if fixed is None else fixed.copy()
    n=len(dx)
    edges=np.stack(np.divmod(a.edges,n),axis=1)
    ii=np.where(np.any(mask[edges],axis=1))[0]
    M=a.M[:,ii];A=a.K[:,ii]
    bb=np.setdiff1d(np.r_[M.indices,A.indices],ii)
    assert not np.intersect1d(ii,a.G.indices).size
    nodes=np.unique(edges[bb])
    assert not mask[nodes].any()
    sl=slice(r*strip.na,(r+1)*strip.na)
    T=a.T[:,sl]
    assert not np.setdiff1d(T.indices,ii).size
    m=a.m
    if a.half:mask[m['mirror']]=False
    inn=np.flatnonzero(mask)
    # Incidence on all edges. Mirrored scalar fluctuations vanish at the equator.
    cols=edges.ravel();rows=np.arange(len(edges)).repeat(2)
    P=sp.csc_matrix((np.tile([-1.,1.],len(edges)),(rows,cols)),shape=(len(edges),n))
    Pi=P[:,inn]
    assert not np.setdiff1d(Pi.indices,ii).size
    Pi=Pi[ii,:].tocsr()
    inner=sp.hstack([M[ii,:],M[bb,:].T]).tocsc()
    Q=-(Pi.T@T[ii,:]).toarray()
    # Check signs against a separate nodal source assembly from the coarse triangles.
    H=np.zeros((n,strip.n))
    small=m['foil'][r]
    centers=a.nodal[small].mean(axis=1)-c
    uv=centers@np.stack([u,w],axis=1)/[.30/m['ns'],.024/m['nw']]+[0 if a.half else m['ns']/2,m['nw']/2]
    i,j=np.floor(uv).astype(int).T
    tri=2*(i*m['nw']+j)+(uv[:,1]-j>uv[:,0]-i)
    mult=len(small)//strip.n
    if hasattr(a,'overlay_loads'):
        ids,tri,load=a.overlay_loads[r]
        np.add.at(H,(ids,tri[:,None]),load)
    else:
        np.add.at(H,(small,tri[:,None]),1./(3*mult))
    Qbasis=H[inn]@strip.Q
    sign_error=rel(Q,Qbasis)
    assert sign_error<2.e-9,sign_error
    # The electrostatic patch uses all exterior nodes, not just end points of tangential boundary edges.
    ip=Pi.T@inner
    bound=np.setdiff1d(np.unique(edges[np.r_[ii,bb]]),inn)
    if a.half:bound=np.setdiff1d(bound,np.unique(m['mirror']))
    nodes=np.union1d(nodes,bound)
    ids=np.searchsorted(nodes,edges[bb])
    Pj=P[np.r_[ii,bb],:][:,nodes]
    si=ip[:,:len(ii)]@Pi
    sb=ip@Pj
    payload=dict(ii=ii,bb=bb,nodes=nodes,Ki=A[ii,:].tocsc(),Kb=A[bb,:].T.tocsr(),Mi=M[ii,:].tocsc(),Mb=M[bb,:].T.tocsr(),
            T=T[ii,:].toarray(),coords=a.nodal[nodes],ids=ids,charge=Q,Si=si.tocsc(),Sb=sb.tocsr())
    return payload,dict(nd_local=len(ii),nb_edge=len(bb),n_node=len(inn),n_boundary=len(nodes),
                        min_boundary=dist[nodes].min(),flux_sign_error=sign_error)

def boundary(strip,s,a,r,gl=3,nt=0):
    c,u,w=directions(a,r)
    p=s['coords'];ids=s['ids'];n=len(p)
    coords=strip.tri
    bary,wq=triangle(nt)
    local=bary@coords
    samples=c+local[:,:,0:1]*u+local[:,:,1:]*w
    samples=np.concatenate([samples,local],axis=2)
    if a.half:
        assert np.max(abs(u-[0.,0.,1.]))<1.e-13
        samples=np.concatenate((samples,samples*[1,1,-1,-1,1]),axis=0)
    ds,dw=gauss(gl)
    step=p[ids[:,1]]-p[ids[:,0]]
    q=p[ids[:,0,None]]+step[:,None]*ds[None,:,None]
    point=np.vstack([p,q.reshape(-1,3)])
    pot=np.empty((len(point),len(samples),13))
    lib().potentials(len(point),len(samples),len(wq),point,samples,wq/(4*np.pi),K,pot)
    if a.half:
        # Minus reflected current: longitudinal component even, lateral component odd.
        image=pot[:,strip.n:]
        mirror=(p[:,2]==0.)
        before=pot[:n,:strip.n,:4]
        assert np.max(abs(before[mirror]-image[:n,:,:4][mirror]),initial=0.)<1.e-10
        primary=pot[:,:strip.n]
        flux=primary[:n,:,:4]-image[:n,:,:4]
        stat=primary[:n,:,-1]-image[:n,:,-1]
    else:
        primary=pot
        flux=primary[:n,:,:4]
        stat=primary[:n,:,-1]
    def vector(wave):
        values=wave[n:,:,:12].reshape(len(step),gl,strip.n,3,4)
        return np.einsum('jgscf,g->csfj',values,dw,optimize=True).transpose(0,2,3,1)
    V=vector(primary)
    Vp=V[0];Vm=V[0]
    if a.half:
        Y=vector(image)
        Vp=V[0]+Y[0]
        Vm=V[0]-Y[0]
        V[1]-=Y[1]
        V[2]-=Y[2]
    long=V[1]@strip.Q-Vp@strip.anchor[:,0]
    side=V[2]@strip.Q-Vm@strip.anchor[:,1]
    magnetic=.5*(long*(step@u)[None,:,None]+side*(step@w)[None,:,None])
    electric=flux.transpose(2,0,1)@strip.Q
    electric=electric[:,ids[:,1]]-electric[:,ids[:,0]]
    return electric,magnetic,stat@strip.Q

def sym(Z):return (Z+Z.swapaxes(-1,-2))*.5
def local_one(a,strip,r,exact,radius=.041,gl=3,nt=0,low=False):
    t=start()
    s,report=support(a,radius,r,strip)
    B=start()
    D,W,Z=boundary(strip,s,a,r,gl,nt)
    P=start()
    Si=s['Si'];Sb=s['Sb'];Q=s['charge']
    stat=sp.linalg.splu(Si).solve(Q-Sb@Z)
    H=Q.T@stat
    electrostatic=exact['electrostatic']-sym(H)
    report.update(setup_s=B[0]-t[0],potentials_s=P[0]-B[0],stat_residual=rel(Si@stat+Sb@Z,Q),stat_asym=rel(H,H.T))
    T=s['T']
    def solve(k,u):
        B=(s['Ki']-k*k*s['Mi']).tocsc()
        G=s['Kb']-k*k*s['Mb']
        rhs=k*k*T
        lu=sp.linalg.splu(B,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
        Y=lu.solve(rhs-G@u)
        return T.T@Y,rel(B@Y+G@u,rhs)
    if low:
        ids=s['ids']
        test,e=solve(.05,Z[ids[:,1]]-Z[ids[:,0]])
        report.update(low_limit=rel(test,-H),low_residual=e)
    data=[];metrics=[]
    for j,k in enumerate(K):
        st=start()
        M,err=solve(k,D[j]+k*k*W[j])
        X=M*(ETA/k)
        L=sym(X);dynam=exact['continuous'][j]-L
        static=-ETA/k*electrostatic
        data.append((L,dynam,static))
        metrics.append(dict(index=r,frequency_mhz=TONES[j],residual=err,local_asym=rel(X,X.T),
                 physical_norm=norm(exact['continuous'][j]),discrete_norm=norm(L),dynamic_norm=norm(dynam),
                 static_norm=norm(static),difference_norm=norm(dynam-static),max_entry=np.max(abs(dynam)),
                 vector_norm=norm(ETA*k*exact['magnetic'][j]),**timer(st)))
    return np.asarray(data),dict(index=r,**report,**timer(t)),metrics

def build(n,l,radius=.041,gl=3,nt=0,order=26,suffix='',verify=False,branch='D'):
    t=start()
    a=field_space(n,l,branch);strip=Strip(a)
    physical=strip.exact(order)
    compare=strip.exact(18)
    check={f'check_{k}':rel(physical[k],compare[k]) for k in ['continuous','magnetic','charge','electrostatic']}
    prep=timer(t)
    if hasattr(a,'overlay_meta'):prep.update(a.overlay_meta)
    fields=[];stats=[];records=[]
    for r in range(12):
        H,meta,rec=local_one(a,strip,r,physical,radius,gl,nt,verify)
        stats.append(meta);records.extend(rec)
        fields.append(H)
        print(n,l,r,meta['nd_local'],meta['nb_edge'],'s',round(meta['elapsed_s'],3),'resid',f"{max(x['residual'] for x in rec):.1e}",'X',f"{rec[1]['dynamic_norm']:.4g}",'diff',f"{rec[1]['difference_norm']:.4g}",flush=True)
    tag=branch+l
    detail=dict(arm=n,level=tag,radius=radius,degree=gl,triangle=nt,order=order,**check,**timer(t))
    assert max(q[k] for q in records for k in ['residual'])<1.e-7
    discrete,dynamic,static=np.asarray(fields).transpose(2,1,0,3,4)
    save(correction_path(n,tag,suffix),discrete=discrete,dynamic=dynamic,static=static,**physical,
         meta=json.dumps(detail),setup=json.dumps(prep),strip_info=json.dumps(stats),freq_info=json.dumps(records),
         central=strip.feed,wide=strip.wide)
    print(detail,flush=True)
    return dynamic

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--layouts',nargs='+',choices=['S1','S2'],default=['S2','S1'])
    parser.add_argument('--grids',nargs='+',choices=['2','2r','3','4','5','6','7'],default=['2','2r','3'])
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--radius',type=float,default=.041)
    parser.add_argument('--line',type=int,default=3)
    parser.add_argument('--triangle',type=int,default=0)
    parser.add_argument('--order',type=int,default=26)
    parser.add_argument('--suffix',default='')
    args=parser.parse_args()
    for l in args.grids:
        for n in args.layouts:
            build(n,l,args.radius,args.line,args.triangle,args.order,args.suffix,args.verify)
