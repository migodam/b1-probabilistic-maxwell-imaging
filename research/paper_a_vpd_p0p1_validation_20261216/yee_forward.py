"""Yee curl-curl data for the P0-1 experiment. No integral kernel evaluations.

The command `python yee_forward.py develop` first solves a separate two-inclusion
problem on 40, 60, and 80 longitudinal cells. `python yee_forward.py cases` then
uses only Yee differences and conservative overlap of the given material cells.
"""
from pathlib import Path
import sys, csv, resource
from time import perf_counter
import numpy as np
from numpy.linalg import norm
from scipy.linalg import lu_factor,lu_solve
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'source'/'vpd_evidence'))
from yee import change,weight,image_block,ROI,ports,M,GAIN,ZERO,H0,fc,L,save_csv
OUT=D/'data'/'yee'
TAB=D/'tables'
EPS=1+1j/300
RATIOS=np.unique([.997,1.002,1.007,1.012,1.017,1.022,.997,1.022,1.067,1.10,1.185,1.246,1.318])
F=fc*RATIOS
EYE=np.eye(M)
def match(U):
    """Load the first M physical ports. Two open receivers draw no current."""
    return U @ np.linalg.inv(EYE-1j*H0*U[:M])
def rel(u,v):
    return norm(u-v)/norm(v)
def maxrss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
def developer():
    """Independent, compact, two-inclusion load at fixed 16^3 cells."""
    x=np.zeros((16,16,16))
    x[4:7,6:9,5:8]=5
    x[9:12,7:10,8:11]=8
    x[10,8,9]=11
    return x
def grid(n):
    N=np.rint(n*L).astype(int)
    return N,L/N
def overlaps(N,h,component):
    """Cell average on the dual cube around each oriented edge."""
    def one(d):
        pos=(np.arange(N[d])+.5*(component==d))[:,None]*h[d]
        edges=np.linspace((L[d]-ROI)/2,(L[d]+ROI)/2,17)
        length=np.minimum(pos+.5*h[d],edges[1:])-np.maximum(pos-.5*h[d],edges[:-1])
        return np.where(length>1.e-13,length/h[d],0.)
    return [one(d) for d in range(3)]
def stagger(n,x):
    N,h=grid(n)
    idx=[];chi=[];sites=[]
    for d in range(3):
        vol=np.einsum('ijk,ai,bj,ck->abc',x,*overlaps(N,h,d),optimize=True)
        assert abs(vol.sum()*np.prod(h)-x.sum()*(ROI/16)**3)<2e-14
        loc=np.where(vol>0)
        idx.append(loc)
        chi.append(vol[loc])
        sites.append(2*np.stack(loc,1)+np.eye(3,dtype=int)[d])
    sizes=np.cumsum([0]+[len(s) for s in sites])
    return idx,np.concatenate(chi),sites,[slice(i,j) for i,j in zip(sizes,sizes[1:])]
class Curl:
    def __init__(self,n):
        self.N,self.h=grid(n)
        self.p=np.ix_(*[2*np.sin(.5*np.pi*np.arange(v)/v)/self.h[d] for d,v in enumerate(self.N)])
        self.p2=sum(a*a for a in self.p)
        pos,widths,self.pol=ports()
        self.modes=[]
        for ctr,w,j in zip(pos,widths,self.pol):
            a,b,c=np.ix_(*[weight(v,d==j,ctr[d],w,self.h[d]) for d,v in enumerate(self.N)])
            self.modes.append(a*b*c)
    def frequency(self,f):
        self.k2=(np.pi*f/1.49896229)**2
        self.inv=1/(self.p2-self.k2*EPS)
        self.alpha=1+.004j*fc/f
    def kernel(self,i,j):
        return ((self.k2 if i==j else 0)-self.p[i]*self.p[j]/EPS)*self.inv
    def direct_transform(self,v,sites):
        """Orthogonal transform path, independent of the image-sum matvec."""
        idx,chi,_,regions=sites
        res=np.zeros(v.shape,complex)
        for j in range(3):
            a=np.zeros(self.N,dtype=v.dtype)
            a[idx[j]]=v[regions[j]]
            modes=change(a,j,False)
            for i in range(3):
                res[regions[i]]+=change(modes*self.kernel(i,j),i,True)[idx[i]]
        return res
    def feeds(self,volumes):
        """Share port transforms across loads at a given frequency."""
        mats=[np.empty((len(chi),M+2),complex) for _,chi,_,_ in volumes]
        Z=np.eye(M+2,dtype=complex)/3
        for i in range(3):
            for j in range(3):
                part=self.kernel(i,j)
                for l in np.where(self.pol==j)[0]:
                    modes=self.modes[l]*part
                    src=change(modes,i,True)
                    for B,(idx,_,_,sl) in zip(mats,volumes):
                        B[sl[i],l]=src[idx[i]]
                    for r in np.where(self.pol==i)[0]:
                        if r<=l:
                            Z[r,l]+=np.sum(self.modes[r]*modes)
                            Z[l,r]=Z[r,l]
        return mats,Z[:,:M]
def dense(model,vol,B):
    idx,chi,sites,sl=vol
    G=np.empty((len(chi),len(chi)),complex)
    for i in range(3):
        for j in range(i,3):
            g=image_block(model.kernel(i,j),sites[i],sites[j],i,j,model.N)
            G[sl[i],sl[j]]=g
            G[sl[j],sl[i]]=g.T
    v=np.random.default_rng(160220067).normal(size=len(chi))
    err=rel(G@v,model.direct_transform(v,vol))
    assert err<1e-10
    X=chi[:,None]*model.alpha
    A=np.asfortranarray(-G*X.T)
    A[np.diag_indices(len(A))]+=1
    b=B[:,:M]
    W=lu_solve(lu_factor(A,overwrite_a=True,check_finite=False),b,check_finite=False)
    P=X*W
    eps=np.max(norm(W-G@P-b,axis=0)/norm(b,axis=0))
    return B.T@P,dict(product=err,residual=eps,iterations=1,device='CPU',gpu_allocated_MiB=0.)
def inspect(T):
    sym=rel(T[:M],T[:M].T)
    spectral_norm=np.linalg.svd(ZERO*EYE+GAIN*T[:M],compute_uv=False)[0]
    assert sym<1e-7 and spectral_norm<1+1e-8
    return dict(reciprocity=sym,sigma_S=spectral_norm)
def metrics(a,b):
    out={}
    for j,tag in [(slice(M),'F16'),(slice(M,None),'H1')]:
        d1=a['T'][:,j]-a['T0'][:,j]
        d2=b['T'][:,j]-b['T0'][:,j]
        out['blank_'+tag]=rel(a['T0'][:,j],b['T0'][:,j])
        out['loaded_'+tag]=rel(a['T'][:,j],b['T'][:,j])
        out['scatter_'+tag]=rel(d1,d2)
    return out
def compare(files,order):
    rows=[]
    for n1,n2 in zip(order,order[1:]):
        with np.load(files[n1]) as a,np.load(files[n2]) as b:
            assert np.array_equal(a['f'],F) and np.array_equal(b['f'],F)
            for label,ratios in [('II',RATIOS[:6]),('III',RATIOS[[0,5,6,7,8,9]]),('H2',RATIOS[-1:])]+[(f'{v:.3f}',[v]) for v in RATIOS[:-1]]:
                ix=np.flatnonzero(np.isin(RATIOS,ratios))
                def get(z):return {k:z[k][ix] for k in ['T','T0']}
                rows.append(dict(coarse=n1,fine=n2,band=label,**metrics(get(a),get(b))))
    return rows
def develop(refine=False):
    OUT.mkdir(exist_ok=True,parents=True)
    files={};rows=[]
    for n in ((100,120) if refine else (40,60,80)):
        t0=perf_counter()
        model=Curl(n)
        vol=stagger(n,developer())
        prep=perf_counter()-t0
        T=[];T0=[]
        for f in F:
            start=perf_counter()
            model.frequency(f)
            (B,),Z=model.feeds([vol])
            mat=perf_counter()
            delta,diag=dense(model,vol,B)
            truth=match(Z+delta)
            T.append(truth);T0.append(match(Z))
            checks=inspect(truth)
            assert diag['residual']<1.e-8
            rows.append(dict(n=n,N='x'.join(map(str,model.N)),ratio=round(f/fc,6),edges=len(B),prep_once_s=prep if f==F[0] else 0.,
                        ports_s=mat-start,wall_s=perf_counter()-start,peak_RSS_MiB=maxrss(),**diag,**checks))
            print('develop',n,round(f/fc,5),len(B),round(rows[-1]['wall_s'],4),flush=True)
        files[n]=OUT/f'dev{n}.npz'
        np.savez_compressed(files[n],T=T,T0=T0,f=F,x=developer(),N=model.N,wall=perf_counter()-t0)
    if refine:
        files[80]=OUT/'dev80.npz'
        save_csv(TAB/'yee_dev_finer_cost.csv',rows)
        save_csv(TAB/'yee_dev_finer_convergence.csv',compare(files,(80,100,120)))
    else:
        save_csv(TAB/'yee_dev_cost.csv',rows)
        save_csv(TAB/'yee_dev_convergence.csv',compare(files,(40,60,80)))
def image_table(a,i,j,N):
    """Exact first half of the parent image_block. Coordinates in half-steps."""
    from scipy.fft import dct,dst
    for d,n in enumerate(N):
        if (d==i)!=(d==j):
            z=np.roll(a,-1,axis=d)
            z.swapaxes(0,d)[-1]=0
            a=dst(z,type=3,axis=d)/(2*n)
        else:
            a=dct(a,type=1,n=n+1,axis=d)/(2*n)
    return np.ascontiguousarray(a)
def gpu_kernel():
    """Second half of image_block, including half-offset antisymmetry."""
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void gather(const double2* tab, const int* xyz, const int* N,
      double2* G, int i, int j, int ix, int jx, int ny, int entries, int ld) {
        int index=blockIdx.x*blockDim.x+threadIdx.x;
        if(index>=entries) return;
        int x=ix+index/ny, y=jx+index%ny;
        int ids[3][2], sgn[3][2];
        #pragma unroll
        for(int d=0;d<3;d++){
          int n=N[d];
          bool odd=(i==d)!=(j==d);
          int stride=(d==2?1:(d==1?N[4]:N[3]*N[4]));
          #pragma unroll
          for(int a=0;a<2;a++){
            int k=(xyz[3*x+d]+(2*a-1)*xyz[3*y+d]+4*n)/2;
            if(k>=2*n) k-=2*n;
            int mul=a ? ((d!=i&&d!=j) ? -1:1) : ((d==i&&j!=d)?-1:1);
            int id=min(k,2*n-k-int(odd));
            ids[d][a]=id*stride;
            sgn[d][a]=(odd&&k>=n)?-mul:mul;
          }
        }
        double2 val=make_double2(0.,0.);
        #pragma unroll
        for(int a=0;a<2;a++)
          #pragma unroll
          for(int b=0;b<2;b++)
            #pragma unroll
            for(int c=0;c<2;c++){
              int id=ids[0][a]+ids[1][b]+ids[2][c];
              double2 w=tab[id];
              int sign=sgn[0][a]*sgn[1][b]*sgn[2][c];
              val.x+=sign*w.x; val.y+=sign*w.y;
            }
        G[ld*x+y]=val;
        if(i!=j) G[ld*y+x]=val;
    }
    """,'gather')
def fill_gpu(model,tables,vol,kernel,G):
    import cupy as cp
    _,_,sites,sl=vol
    xyz=cp.asarray(np.vstack(sites).astype('i'))
    for (i,j),table in tables.items():
        dims=cp.asarray(np.r_[model.N,table.shape[1:]].astype('i'))
        m=len(sites[i])*len(sites[j])
        kernel(((m+255)//256,),(256,),(table,xyz,dims,G,*map(np.int32,[
            i,j,sl[i].start,sl[j].start,len(sites[j]),m,G.shape[1]])))
def gcr(G,chi,B):
    """Block residual minimization with double-precision defect correction.

    On a correction cycle A*U=Q, Q^*Q=I. Subtracting Q Q^*r from r adds
    U Q^*r to the current. QR factors are tiny; restart using full precision.
    """
    import torch as t
    P=t.zeros_like(B)
    rhs=chi*B
    scale=t.linalg.vector_norm(rhs,dim=0)
    Gs=G.to(t.complex64)
    X=chi.to(t.complex64)
    count=0
    for outer in range(8):
        r=rhs-P+chi*(G@P) if outer else rhs
        errcol=t.linalg.vector_norm(r,dim=0)
        err=float((errcol/scale).max())
        if err<5e-10:
            return P,err,count,outer
        q=(r/errcol).to(t.complex64)
        p=t.zeros_like(q)
        Q=U=None
        for k in range(24):
            count+=1
            w=q
            z=w-X*(Gs@w)
            if k:
                # Correct residual directions and preimages in tandem.
                a=Q.mH@z
                z=z-Q@a
                w=w-U@a
                a=Q.mH@z
                z=z-Q@a
                w=w-U@a
            s,R=t.linalg.qr(z)
            u=t.linalg.solve_triangular(R,w,upper=True,left=False)
            coeff=s.mH@q
            p=p+u@coeff
            q=q-s@coeff
            if k%4==3 and float(t.linalg.vector_norm(q,dim=0).max())<2e-5:break
            Q=t.cat([Q,s],dim=1) if k else s
            U=t.cat([U,u],dim=1) if k else u
        P+=p*errcol
    raise RuntimeError(('GCR residual',err))
def solve_gpu(model,tables,vol,B,kernel,G):
    import torch as t
    import cupy as cp
    t.cuda.reset_peak_memory_stats()
    rstart=perf_counter()
    fill_gpu(model,tables,vol,kernel,G)
    t.cuda.synchronize()
    tb=perf_counter()
    v=np.random.default_rng(160220067).normal(size=len(B))
    product=rel((G@cp.asarray(v.astype(complex))).get(),model.direct_transform(v,vol))
    assert product<1.e-10,product
    g=t.as_tensor(G,device='cuda')
    b=t.as_tensor(np.ascontiguousarray(B[:,:M]),device='cuda')
    chi=t.as_tensor(model.alpha*vol[1][:,None],device='cuda')
    t.cuda.synchronize()
    tg=perf_counter()
    P,err,k,outer=gcr(g,chi,b)
    delta=B.T@P.cpu().numpy()
    t.cuda.synchronize()
    mempool=cp.get_default_memory_pool().used_bytes()
    return delta,dict(product=product,residual=err,iterations=k,corrections=outer,
                   fill_s=tb-rstart,check_s=tg-tb,solve_s=perf_counter()-tg,
                   device=t.cuda.get_device_name(0),gpu_allocated_MiB=(t.cuda.max_memory_allocated()+mempool)/1024**2)
def cases(levels=(80,60)):
    import cupy as cp
    import torch as t
    import specimens
    OUT.mkdir(parents=True,exist_ok=True)
    TAB.mkdir(parents=True,exist_ok=True)
    begin=perf_counter()
    t.backends.cuda.matmul.allow_tf32=False
    kernel=gpu_kernel()
    cp.cuda.Device(0).use()
    t.cuda.synchronize()
    print('runtime',np.__version__,t.__version__,cp.__version__,t.cuda.get_device_name(0),flush=True)
    for n in levels:
        t0=perf_counter()
        files=[OUT/('Y%02d%s.npz'%(j,'' if n==80 else f'_{n}')) for j in range(1,7)]
        model=Curl(n)
        volumes=[stagger(n,specimens.material('Y',j)) for j in range(1,7)]
        m=max(len(x[1]) for x in volumes)
        G=cp.empty(m*m,dtype=cp.complex128)
        prep=perf_counter()-t0
        data=[[] for _ in files];blank=[];rows=[]
        for k,f in enumerate(F):
            start=perf_counter()
            model.frequency(f)
            mats,Z=model.feeds(volumes)
            blank.append(match(Z))
            tb=perf_counter()
            tables={(i,j):cp.asarray(image_table(model.kernel(i,j),i,j,model.N)) for i in range(3) for j in range(i,3)}
            t.cuda.synchronize()
            ta=perf_counter()
            for j,vol in enumerate(volumes):
                s=perf_counter()
                count=len(vol[1])
                delta,diag=solve_gpu(model,tables,vol,mats[j],kernel,G[:count**2].reshape(count,count))
                T=match(Z+delta)
                checks=inspect(T)
                data[j].append(T)
                row=dict(target='Y%02d'%(j+1),n=n,N='x'.join(map(str,model.N)),ratio=round(f/fc,6),
                         edges=count,prep_once_s=prep if (k==0 and j==0) else 0.,
                         ports_once_s=tb-start if j==0 else 0.,tables_once_s=ta-tb if j==0 else 0.,
                         exclusive_s=perf_counter()-s,peak_RSS_MiB=maxrss(),**diag,**checks)
                rows.append(row)
                print(n,j+1,k,'wall %.3f'%row['exclusive_s'],'iters',diag['iterations'],'res %.2e'%diag['residual'],
                      'product %.2e'%diag['product'],'total %.3f'%(perf_counter()-begin),flush=True)
            del tables
            save_csv(TAB/f'yee_cases_cost{n}.csv',rows)
        # Same setup and all-port projections used by all six. Report allocation separately.
        shared=sum(r['prep_once_s']+r['ports_once_s']+r['tables_once_s'] for r in rows)
        for j,path in enumerate(files):
            work=sum(r['exclusive_s'] for r in rows if r['target']=='Y%02d'%(j+1))
            np.savez_compressed(path,T=data[j],T0=blank,f=F,wall=work+shared/6,
                                exclusive=work,shared_all=shared,N=model.N)
        del G
        cp.get_default_memory_pool().free_all_blocks()
        t.cuda.empty_cache()
        print('complete',n,perf_counter()-t0,'overall',perf_counter()-begin,flush=True)
    if set(levels)=={60,80}:evaluate()
def evaluate():
    rows=[]
    for j in range(1,7):
        key=f'Y{j:02d}'
        for r in compare({80:OUT/(key+'.npz'),60:OUT/(key+'_60.npz')},[60,80]):
            rows.append(dict(target=key,**r))
    save_csv(TAB/'yee_cases_convergence.csv',rows)
def physical_curl(e,h,adjoint=False):
    """Real-space topological differences. Missing PEC tangential edges are zero."""
    def derivative(x,j):
        if not adjoint:
            return (np.roll(x,-1,axis=j)-x)/h[j]
        d=(x-np.roll(x,1,axis=j))/h[j]
        d.swapaxes(0,j)[0]=0
        return d
    return [derivative(e[(i+2)%3],(i+1)%3)-derivative(e[(i+1)%3],(i+2)%3) for i in range(3)]
def verify():
    """Check the actual PEC finite-difference equation without a modal formula in the residual."""
    rows=[]
    for n in (40,60,80):
        start=perf_counter()
        model=Curl(n)
        N,h=model.N,model.h
        rng=np.random.default_rng(621216033)
        S=[rng.normal(size=N) for _ in range(3)]
        for i in range(3):
            for d in range(3):
                if i!=d:S[i].swapaxes(0,d)[0]=0
        C=[change(s,i,False) for i,s in enumerate(S)]
        f110=1.49896229/np.pi*np.linalg.norm([p.ravel()[1] for p in model.p[:2]])
        prep=perf_counter()-start
        for a in (.997,1.022,1.318):
            t=perf_counter()
            model.frequency(a*fc)
            E=[change(sum(model.kernel(i,j)*C[j] for j in range(3)),i,True) for i in range(3)]
            CC=physical_curl(physical_curl(E,h),h,adjoint=True)
            error=norm(np.array(CC)/model.k2-EPS*np.array(E)-np.array(S))/norm(S)
            assert error<1.e-9,error
            rows.append(dict(n=n,ratio=a,curl_residual=error,f110_continuum_GHz=fc,f110_discrete_GHz=f110,
                         shift_linewidths=300*(f110/fc-1),setup_once_s=prep if a==.997 else 0.,
                         wall_s=perf_counter()-t,peak_RSS_MiB=maxrss()))
    save_csv(TAB/'yee_stencil_verification.csv',rows)
def details():
    """Recompute every mesh difference from the sealed waves. No fitted material."""
    for levels,name in [((40,60,80),'yee_dev_convergence'),((80,100,120),'yee_dev_finer_convergence')]:
        path={n:OUT/f'dev{n}.npz' for n in levels}
        if all(p.is_file() for p in path.values()):
            save_csv(TAB/(name+'.csv'),compare(path,levels))
    evaluate()
    groups=['yee_dev_cost','yee_dev_finer_cost','yee_cases_cost80','yee_cases_cost60']
    checks=[];work=[]
    for name in groups:
        path=TAB/(name+'.csv')
        if not path.is_file():continue
        with path.open() as f:rows=list(csv.DictReader(f))
        for n in sorted({int(r['n']) for r in rows}):
            group=[r for r in rows if int(r['n'])==n]
            def peak(k):return max(float(r[k]) for r in group)
            def total(k):return sum(float(r[k]) for r in group)
            isdev='dev' in name
            label='development' if isdev else 'P0-1'
            if isdev:seconds=float(np.load(OUT/f'dev{n}.npz')['wall'])
            else:
                seconds=sum(float(np.load(OUT/('Y%02d%s.npz'%(j,'' if n==80 else f'_{n}')))['wall']) for j in range(1,7))
            checks.append(dict(dataset=label,n=n,solves=len(group),max_transform_difference=peak('product'),
                           max_relative_residual=peak('residual'),max_reciprocity=peak('reciprocity'),max_sigma_S=peak('sigma_S')))
            work.append(dict(dataset=label,n=n,solves=len(group),device=group[0]['device'],max_edges=int(peak('edges')),
                       max_iterations=int(peak('iterations')),peak_RSS_MiB=peak('peak_RSS_MiB'),GPU_active_MiB=peak('gpu_allocated_MiB'),
                       measured_work_s=seconds,
                       shared_s=total('prep_once_s') if isdev else total('prep_once_s')+total('ports_once_s')+total('tables_once_s')))
    save_csv(TAB/'yee_equations.csv',checks)
    save_csv(TAB/'yee_work.csv',work)
    with (TAB/'yee_cases_convergence.csv').open() as f:rows=list(csv.DictReader(f))
    collect=[];limits=[]
    for band,view in [('II','F16'),('III','F16'),('II','H1'),('III','H1'),('H2','F16')]:
        group=[r for r in rows if r['band']==band]
        sig=np.array([float(r['scatter_'+view]) for r in group])
        collect.append(dict(band=band,ports=view,n_coarse=60,n_fine=80,objects=len(sig),
                           median_relative_change=np.median(sig),minimum=sig.min(),maximum=sig.max(),
                           median_multiple_60dB=1000*np.median(sig)))
        for r,v in zip(group,sig):
            if v>0.001:
                limits.append(dict(target=r['target'],band=band,ports=view,n_coarse=60,n_fine=80,
                                   relative_change=v,multiple_60dB=1000*v))
    # Characterize the mesh perturbation itself, without invoking the inversion.
    parts=[]
    for i in range(1,7):
        signal=[]
        for suf in ('_60',''):
            with np.load(OUT/f'Y{i:02d}{suf}.npz') as z:
                signal.append((z['T']-z['T0'])[:,:M])
        for band,ix in [('II',range(6)),('III',[0,5,6,7,8,9]),('H2',[10])]:
            a,b=[z[list(ix)] for z in signal]
            gap=a-b
            vals=np.linalg.svd(gap,compute_uv=False)
            parts.append(dict(target=f'Y{i:02d}',band=band,all_F16=rel(a,b),
                        diagonal=rel(a*EYE,b*EYE),off_diagonal=rel(a*(1-EYE),b*(1-EYE)),
                        diagonal_energy_share=(norm(gap*EYE)/norm(gap))**2,
                        sum_first_singular_energy_share=(norm(vals[:,0])/norm(gap))**2))
    save_csv(TAB/'yee_mesh_components.csv',parts)
    save_csv(TAB/'yee_mesh_summary.csv',collect)
    if limits:save_csv(TAB/'yee_mesh_limits.csv',limits)
if __name__=='__main__':
    {'verify':verify,'develop':develop,'refine':lambda:develop(True),'cases':cases,'evaluate':details}[sys.argv[1]]()
