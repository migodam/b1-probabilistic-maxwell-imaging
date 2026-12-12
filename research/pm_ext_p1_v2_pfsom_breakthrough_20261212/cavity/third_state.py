"""Theory §7. Binary symmetries lifted to real Maxwell media. No test objects."""
from itertools import combinations,product
import csv,argparse
from common import *
from network import real_rows,upper_jac
from inverse import _scattering

def pack(w):
    c=upper(w).ravel()
    return np.r_[c.real,c.imag]
def lift(n):
    i,j=np.triu_indices(n)
    m=len(i)
    b=np.zeros((n,n,m),complex)
    b[i,j]=b[j,i]=np.eye(m)
    return b
def svd(v):
    u,s,vh=linalg.svd(v,full_matrices=False,lapack_driver='gesvd')
    r=int(np.sum(s>s[0]*1e-12))
    return u[:,:r],s,vh[:r].T
def table(file,rows):
    path=HERE/'evidence'/file
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def spectrum(s,a,g,j,ctr=False):
    _,J=load(s,a,g,j)
    b=lift(len(s))
    _,N=load(s,a,g,b)
    if ctr:
        N=N-N.mean(0,keepdims=True)
        J=J-J.mean(0,keepdims=True)
    h=upper_jac(N).reshape(-1,N.shape[-1])
    return h,real_rows(upper_jac(J))

def fibre(study,x,s,a,g2,g3,q,U,R,sigma,levels):
    all2=np.array(list(product(levels,repeat=g2.shape[1])))
    w2=load(s,a,g2)[0]
    w3=load(s,a,g3)[0]
    many=load(s,a,all2)[0]
    q=q*np.sign(q[np.argmax(abs(q))])
    for dec in range(28):
        t=.1*2.**(-dec)
        y=x+t*q
        for it in range(12):
            if y.min()<.05 or y.max()>2: break
            S,J=_scattering(study.model,y,True)
            w,dw=load(S,a,g2,J)
            h=R.T@pack(w-w2)
            if np.linalg.norm(h)<5e-15:
                d2=load(S,a,all2)[0]-many
                if np.linalg.norm(pack(d2))>1e-11:break
                d3=load(S,a,g3)[0]-w3
                info=dict(t=t,halved=dec,corrections=it,x_min=y.min(),x_max=y.max(),
                          dx=np.linalg.norm(y-x),dx_lift=np.linalg.norm(y-x-t*q),
                          ds_full=np.linalg.norm(pack(S-s)),two_256=np.linalg.norm(pack(d2)),
                          two_basis=np.linalg.norm(pack(w-w2)),three_20=np.linalg.norm(pack(d3)),
                          three_20_sigma=np.linalg.norm(pack(d3))/sigma)
                return info,dict(x=x,y=y,S=s,S1=S,q=q,nominal2=g2,nominal3=g3,
                              all2=all2,binary_gap=d2,ternary_gap=d3,thermal_sigma=sigma)
            y-=U@linalg.solve(R.T@real_rows(upper_jac(dw))@U,h)
    raise RuntimeError('No finite continuation satisfied all binary readouts.')

def study(g,base,profile,finite,supplement):
    st=study_for(g)
    a=st.arrays['p4_active']; gamma=st.arrays[COND+'_gamma']
    sigma=st.contract['conditions'][COND]['thermal_sigma']
    levels=np.unique(gamma)
    pairs=list(combinations(range(len(levels)),2))
    assert len(levels)==3
    largest=max(pairs,key=lambda p:abs(levels[p[0]]-levels[p[1]]))
    x=np.full(216,.45)
    s,j=_scattering(st.model,x,True)
    k0=real_rows(upper_jac(j))
    _,s0,Z=svd(k0)
    assert Z.shape[1]==156
    m=gamma.shape[1]
    b=passive_indices(len(s),a)
    factor=.10*np.sqrt(len(x))/sigma
    def register(name,h,k):
        R,d,U=svd(k)
        nd=linalg.svdvals(h)
        r=int((nd>1e-12*nd[0]).sum())
        row=dict(geometry=g,design=name,network_complex_rank=r,material_real_rank=U.shape[1],
                 null=len(x)-U.shape[1],thermal=int((d*factor>=1).sum()),
                 min_nonzero_network=nd[r-1],network_smax=nd[0],
                 min_nonzero_material=d[U.shape[1]-1],material_smax=d[0],
                 gauge_rank='',gauge_residual='',extra_direct_above='',extra_cond_above='',
                 extra_direct_max='',extra_cond_max='',extra_cond_min='')
        base.append(row)
        return R,U,row
    H3,K3=spectrum(s,a,gamma,j)
    if not supplement:
        register('123',H3,K3)
        register('123-centered',*spectrum(s,a,gamma,j,True))
    for pair in pairs:
        code=''.join(str(i+1) for i in pair)
        states=levels[list(pair)]
        g2=states[np.argmin(abs(gamma[:,:,None]-states),axis=-1)]
        if supplement:
            code+='-37'
            g2=np.full((1+m+m*(m-1)//2,m),states[0])
            for ic,ids in enumerate([*combinations(range(m),1),*combinations(range(m),2)],1):
                g2[ic,list(ids)]=states[1]
        h,k=spectrum(s,a,g2,j)
        R,U,row=register(code,h,k)
        eye=np.eye(len(s))
        v=np.array([np.outer(eye[:,i]-states[0]*s[:,i],eye[:,i]-states[1]*s[:,i]) for i in b])
        z=upper(.5*(v+v.transpose(0,2,1))).T
        row.update(gauge_rank=np.linalg.matrix_rank(z),
                   gauge_residual=np.linalg.norm(h@z)/(np.linalg.norm(h)*np.linalg.norm(z)))
        # The subspace inside the 156-dimensional network row space invisible to this codebook.
        V=Z@linalg.null_space(U.T@Z,rcond=1.e-12)
        if U.shape[1]!=156-2*m: print('Extra binary losses',code,U.shape[1])
        Ku=K3@U
        P=linalg.qr(Ku,mode='economic')[0]
        J=K3@V
        _,sd,W=svd(J)
        sc=linalg.svdvals(J-P@(P.T@J))
        row.update(extra_direct_above=int(sum(sd*factor>=1)),extra_cond_above=int(sum(sc*factor>=1)),
                   extra_direct_max=sd[0]*factor,extra_cond_max=sc[0]*factor,extra_cond_min=sc[-1]*factor)
        for r,(raw,cond) in enumerate(zip(sd,sc)):
            profile.append(dict(geometry=g,design=code,mode=r+1,direct_s=raw,conditional_s=cond,
                                thermal_sigma=sigma,raw=raw*factor,conditioned=cond*factor))
        if pair==largest:
            info,arr=fibre(st,x,s,a,g2,gamma,V@W[:,0],U,R,sigma,states)
            finite.append(dict(geometry=g,design=code,**info))
            suffix='_37' if supplement else ''
            save(CACHE/'witness'/f'{g}_binary{suffix}.npz',**arr,V=V,U=U,K2=k,K3=K3,Kfull=k0)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--supplement-only',action='store_true')
    args=parser.parse_args()
    def old(name):
        if not args.supplement_only:return []
        with (HERE/'evidence'/name).open() as stream:
            return [{('two_basis' if k=='two_20' else k):v for k,v in row.items()} for row in csv.DictReader(stream) if not row['design'].endswith('-37')]
    base,profile,finite=map(old,['third_state.csv','third_state_spectrum.csv','third_state_materials.csv'])
    with threadpool_limits(limits=1):
        for sup in ([True] if args.supplement_only else [False,True]):
            for geometry in GEOS:study(geometry,base,profile,finite,sup)
    table('third_state.csv',base)
    table('third_state_spectrum.csv',profile)
    table('third_state_materials.csv',finite)
