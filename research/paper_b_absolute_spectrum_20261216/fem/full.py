"""Open-circuit chamber response with paired local reactance, feed and wall conditions."""
from reaction import *
import pymetis,argparse,gc,itertools
from scipy.linalg import inv,solve,eigvalsh
from scipy.sparse.linalg import splu

BACKGROUNDS=('empty','sphere','sphere16')
LEVELS=('2','2r','3')
def diag(a):return np.diag(a)
def matrix(z):return sp.block_diag([sp.csc_matrix(m) for m in z],format='csc')
def feedmap(z):return np.kron(np.eye(12),z[:,None])
def leveltag(l,kind):return kind+l

def setup(n,l,suffix='',branch='D'):
    t=start()
    a=field_space(n,l,branch)
    a.branch=branch
    s=load(correction_path(n,branch+l,suffix))
    assert np.array_equal(a.B,feedmap(s['central']))
    assert rel(a.B.T@a.B,np.eye(12)*int(a.m['nw']))<1.e-12
    h,m=ev.mass16(a)
    C=a.localM[a.first:]*fe.sphere()[a.cell,None,None]
    finite={'sphere':ev.matrix(a,C),'sphere16':ev.matrix(a,h)}
    for X in finite.values():X.eliminate_zeros()
    a.patches=finite
    a.support=np.unique(np.concatenate([p.indices for p in finite.values()]))
    a.local=s;a.label=n;a.grid=l;a.suffix=suffix
    a.wall=np.flatnonzero(a.G.diagonal()>0.)
    assert not np.intersect1d(a.wall,a.support).size
    a.prep=dict(**m,**timer(t))
    a.order={}
    return a

def active(a,pec):
    all_dofs=np.arange(a.nd+a.nstrip)
    return np.setdiff1d(all_dofs,a.wall,assume_unique=True) if pec else all_dofs

def ordering(a,D,pec):
    if pec not in a.order:
        keep=active(a,pec)
        outside=np.setdiff1d(keep,a.support,assume_unique=True)
        F=D[outside,:][:,outside].astype(bool);F.setdiag(False);F.eliminate_zeros()
        graph=F.maximum(F.T).tocsr();graph.sort_indices()
        perm,_=pymetis.nested_dissection(pymetis.CSRAdjacency(graph.indptr,graph.indices),
                                           options=pymetis.Options(seed=154))
        a.order[pec]=(np.r_[outside[perm],a.support],keep)
    return a.order[pec]

def configure(a,f,kind='dynamic'):
    j=TONES.index(f)
    X=matrix(a.local[kind][j])
    D=a.assemble(f,np.zeros(512))-1j*sp.block_diag([sp.csc_matrix((a.nd,a.nd)),X],format='csc')
    return D,X

def rhsblock(a,pec,wide):
    tags=['W'] if pec else [a.branch]
    B=a.B
    if wide and not pec and a.branch=='D':
        B=np.column_stack([B,feedmap(a.local['wide'])]);tags.append('F')
    rhs=np.vstack((np.zeros((a.nd,B.shape[1])), -B)).astype(complex)
    return B,rhs,tags

def unit(a,f,bg,kind,B,rhs,D,X,field,keep,initial):
    tic=start()
    Y=B.T@field[a.nd:]
    V=inv(Y);full=field@V
    E=full[:a.nd];J=full[a.nd:];factor=2 if a.half else 1
    z=factor*V
    q=2j*np.pi*f/3000/ETA
    x=np.zeros(512) if bg=='empty' else fe.sphere() if bg=='sphere' else ev.ball16()
    m=a.M@E
    F=D@full
    rec=0.
    if bg!='empty':
        delta=a.patches[bg]@E
        m+=delta;F[:a.nd]+=q*delta
        z0,E0=initial
        rec=rel(z-z0,-factor*q*E0.T@delta)
    G=a.G@E
    strip=factor*J.conj().T@(a.R@J)
    wall=factor*E.conj().T@G
    patch=factor*J.conj().T@(X@J)
    k=K[TONES.index(f)]
    magnetic=factor*E.conj().T@(a.K@E)/(k*ETA)
    electric=factor*k*E.conj().T@m/ETA
    reconstructed=wall+strip+1j*(patch+magnetic-electric)
    residual=rel(F[keep],(rhs@V)[keep])
    checks=dict(residual=residual,conservation=rel(B.T@J,np.eye(12)),two_bg=rec,reciprocity=rel(z,z.T),
                energy=rel(strip+wall,(z+z.conj().T)*.5),complex_energy=rel(reconstructed,z))
    if kind=='W':
        assert not np.any(E[a.wall])
        checks.update(wall_readout=norm(wall))
    data=dict(z=z,x=x,current=J,loss_wall=wall,loss_strip=strip,patch=patch,magnetic=magnetic,electric=electric)
    if bg!='sphere16':
        dz=et.cells(a,f,E)
        data['dz']=dz
        checks.update(dz_sym=rel(dz,dz.transpose(0,2,1)))
        if a.half:
            dz3=dz.reshape(64,8,12,12)
            checks.update(parity=rel(dz3[:,:4],dz3[:,7:3:-1]))
    minimum=eigvalsh((z+z.conj().T)*.5)[0]
    assert max(checks.values())<1.e-6 and minimum>0.,(kind,bg,minimum,checks)
    summary=dict(arm=a.label,level=kind+a.grid,frequency_mhz=f,background=bg,nd=a.nd,nstrip=a.nstrip,
         active_system=len(keep),wall_edges=len(a.wall),support=len(a.support),wall_ohm=0. if kind=='W' else RS,
         strip_ohm=RS,feed_halfwidth=.30/(2*14) if kind=='F' else 0.,real_min=minimum,**checks,**timer(tic))
    return data,summary,E

def solve_batch(a,f,pec,keepfield=True):
    main=start()
    D,X=configure(a,f)
    p,keep=ordering(a,D,pec)
    B,rhs,tags=rhsblock(a,pec,a.grid in LEVELS)
    work=D[p][:,p].tocsc();work.sort_indices()
    t1=start()
    lu=splu(work,permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    del work
    t2=start()
    assert np.array_equal(lu.perm_r,np.arange(len(p))) and np.array_equal(lu.perm_c,lu.perm_r)
    print(a.label,a.grid,f,tags,"LU",lu.nnz,"wall",round(t2[0]-t1[0],3),"MiB",round(fe.rss()),flush=True)
    def inverse(b):
        y=np.zeros_like(b)
        y[p]=lu.solve(np.asfortranarray(b[p]))
        return y
    standard=inverse(rhs)
    for i in range(2):
        err=rhs-D@standard
        if norm(err[keep])<=1.e-11*norm(rhs):break
        standard+=inverse(err)
    t3=start()
    si=a.support;nb=len(si)
    L=lu.L[-nb:,-nb:].toarray();U=lu.U[-nb:,-nb:].toarray()
    tail=L@U
    del L,U
    t4=start()
    common=dict(arm=a.label,grid=a.grid,frequency_mhz=f,branches='+'.join(tags),lu_nnz=lu.nnz,nnz=D.nnz,
            prepare_s=a.prep['elapsed_s'],prepare_cpu_s=a.prep['cpu_s'],
            assemble_s=t1[0]-main[0],factor_s=t2[0]-t1[0],empty_solve_s=t3[0]-t2[0],
            submatrix_s=t4[0]-t3[0],shared_s=t4[0]-main[0],shared_cpu_s=t4[1]-main[1])
    costs=[];refs={}
    for bg in BACKGROUNDS:
        tic=start()
        test=0.
        if bg=='empty':raw=standard
        else:
            q=2j*np.pi*f/3000/ETA
            delta=q*a.patches[bg][si,:][:,si].toarray()
            sol=solve(tail+delta,tail@standard[si],check_finite=False)
            change=np.zeros_like(rhs);change[si]=delta@sol
            raw=standard-inverse(change)
            test=rel(raw[si],sol)
            assert test<1.e-7,test
        tm=timer(tic)
        branch=[]
        for j,kind in enumerate(tags):
            ix=slice(12*j,12*(j+1))
            data,row,E=unit(a,f,bg,kind,B[:,ix],rhs[:,ix],D,X,raw[:,ix],keep,refs.get(kind))
            if bg=='empty':refs[kind]=(data['z'],E)
            row.update(schur_error=test,shared_wall_s=common['shared_s'],shared_cpu_s=common['shared_cpu_s'],
                    rhs_update_s=tm['elapsed_s'],rhs_update_cpu_s=tm['cpu_s'])
            name=outpath(a.label,kind+a.grid,f,bg)
            save(name,**data,arm=a.label,frequency_mhz=f,level=kind+a.grid,background=bg,eta=ETA,rs=RS,meta=json.dumps(row))
            if keepfield:save(OUT/'fields'/name.name,E=E)
            z=data['z'][0,0]
            print(name.name,'Z11',round(z.real,4),round(z.imag,4),'energy',f"{row['energy']:.3g}",flush=True)
            branch.append(row)
        costs.append(dict(background=bg,time_s=tm['elapsed_s']+sum(r['elapsed_s'] for r in branch),
            time_cpu_s=tm['cpu_s']+sum(r['cpu_s'] for r in branch)))
    common.update(**timer(main),work_s=common['shared_s']+sum(r['time_s'] for r in costs),
              work_cpu_s=common['shared_cpu_s']+sum(r['time_cpu_s'] for r in costs))
    p=OUT/'log'/f'{a.label}_{tags[0]}{a.grid}_{f}.json';p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(dict(shared=common,states=costs),indent=2))
    return common

def run(n,l,tones=TONES,modes=('D','W'),keepfield=True):
    a=setup(n,l)
    for f in tones:
        for mode in modes:
            if (OUT/'log'/f'{n}_{mode}{l}_{f}.json').is_file() and all(outpath(n,kind+l,f,bg).is_file()
                    for kind in ('DF' if mode=='D' and l in LEVELS else mode) for bg in BACKGROUNDS):
                print('already solved',n,l,f,mode,flush=True)
                continue
            solve_batch(a,f,mode=='W',keepfield);gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--layouts',nargs='+',choices=['S1','S2'],default=['S1','S2'])
    p.add_argument('--grids',nargs='+',choices=(*LEVELS,'4','5','6','7'),default=LEVELS)
    p.add_argument('--modes',nargs='+',choices=['D','W'],default=['D','W'])
    p.add_argument('--tones',nargs='+',type=int,choices=TONES,default=TONES)
    p.add_argument('--omit-fields',action='store_true')
    a=p.parse_args()
    if a.pilot:
        run('S2','2',[3500],a.modes,not a.omit_fields)
        run('S1','2',[3000],a.modes,not a.omit_fields)
    else:
        for l,n in itertools.product(a.grids,a.layouts):
            run(n,l,a.tones,a.modes,not a.omit_fields)
            gc.collect()
