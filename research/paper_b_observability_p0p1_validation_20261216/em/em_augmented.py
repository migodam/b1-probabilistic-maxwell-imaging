"""Reuse the exterior of a tetrahedral solve for the two archived sphere integrals.
The smaller support-last matrix below changes no physical current basis or port map.
"""
from em_tangent import *
from em_enrich import Enriched
from em_volume import mass16,ball16,matrix,shift
import argparse,gc,pymetis

def setup(a,include16):
    t=start()
    C=a.localM[a.first:]*sphere()[a.cell,None,None]
    small={'sphere':matrix(a,C)}
    info={}
    if include16:
        H,info=mass16(a)
        small['sphere16']=matrix(a,H)
    patches={}
    for name,U in small.items():
        U.eliminate_zeros()
        patches[name]=shift(a,U)
    support=np.unique(np.concatenate([U.indices for U in small.values()]))
    D=a.assemble(3000,np.zeros(512))
    outside=np.setdiff1d(np.arange(D.shape[0]),support)
    mask=D[outside,:][:,outside].astype(bool)
    mask.setdiag(False);mask.eliminate_zeros()
    graph=mask.maximum(mask.T).tocsr();graph.sort_indices()
    perm,_=pymetis.nested_dissection(pymetis.CSRAdjacency(graph.indptr,graph.indices),
                                   options=pymetis.Options(seed=154))
    ordering=np.r_[outside[perm],support]
    return patches,ordering,len(support),dict(**info,**timer(t))

def record(a,f,bg,D,sol,z0,E0,patches,clock,data,keep):
    Y=a.B.T@sol[a.nd:]
    V=inv(Y);full=sol@V
    E=full[:a.nd];j=full[a.nd:]
    fac=2 if a.half else 1
    z=fac*V
    energy=fac*(E.conj().T@(a.G@E)+j.conj().T@(a.R@j))
    rec=0.
    q=2j*np.pi*f/3000/ETA
    if bg!='empty':
        test=-q*fac*E0.T@(patches[bg][:a.nd,:a.nd]@E)
        rec=rel(z-z0,test)
    checks=dict(residual=rel(D@sol,a.rhs),current_residual=rel(a.B.T@j,np.eye(12)),
        unit_current_residual=rel(D@full,a.rhs@V),reciprocity=rel(z,z.T),
        energy_error=rel(energy,(z+z.conj().T)/2),two_background_error=rec)
    payload={}
    if bg!='sphere16':
        tm=start();dz=cells(a,f,E)
        tg=start();dg=motion(a,f,E)
        d2=dz.reshape(64,8,12,12)
        data.update(material_odd=norm(d2[:,:4]-d2[:,7:3:-1])/np.sqrt(2.)/norm(dz),
                    material_s=tg[0]-tm[0],motion_s=time.perf_counter()-tg[0])
        checks.update(material_sym=rel(dz,dz.transpose(0,2,1)),motion_sym=rel(dg,dg.transpose(0,2,1)))
        payload.update(dz=dz,dg=dg)
    positive=eigvalsh((z+z.conj().T)*.5)[0]
    if max(checks.values())>1.e-6 or positive<=0:
        raise RuntimeError((a.arm,a.level,f,bg,checks,positive))
    x=np.zeros(512) if bg=='empty' else (sphere() if bg=='sphere' else ball16())
    out=path(a.arm,a.level,f,bg)
    row=dict(arm=a.arm,level=a.level,frequency_mhz=f,background=bg,**checks,real_min=positive,
             **data,**timer(clock))
    save(out,z=z,x=x,frequency_mhz=f,arm=a.arm,level=a.level,background=bg,eta=ETA,rs=RS,
        mechanical_scale=np.array([MOUNT,MOUNT,MOUNT,1.]),meta=json.dumps(row),**payload)
    if keep:save(RUN/'fields'/out.name,E=E,j=j)
    print(a.arm,a.level,f,bg,a.nd,'Z11',z[0,0],*[f"{float(row[k]):.4g}" for k in
         ('energy_error','two_background_error','elapsed_s','cpu_s','peak_mib')],flush=True)
    return z,E

def solve_freq(a,cache,f,keep):
    patches,p,n,prepare=cache
    common=dict(system=len(p),nd=a.nd,ngrad=a.nd-a.nd0,nstrip=a.nstrip,method='exterior_first',
                support=n,build_s=a.build_time['elapsed_s']+prepare['elapsed_s'],
                build_cpu_s=a.build_time['cpu_s']+prepare['cpu_s'])
    common.update({k:v for k,v in prepare.items() if k.startswith('mass16')})
    tic=start()
    D=a.assemble(f,np.zeros(512))
    t1=start()
    F=D[p][:,p].tocsc()
    F.sort_indices()
    t2=start()
    lu=splu(F,permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    del F
    t3=start()
    assert np.all(lu.perm_c==np.arange(len(p))) and np.all(lu.perm_r==np.arange(len(p)))
    print('LU',a.arm,a.level,f,lu.nnz,'rss',rss(),flush=True)
    def inverse(b):
        y=np.empty_like(b)
        y[p]=lu.solve(np.asfortranarray(b[p]))
        return y
    main=inverse(a.rhs)
    for _ in range(2):
        residual=a.rhs-D@main
        if norm(residual)<1.e-11*norm(a.rhs):break
        main+=inverse(residual)
    detail=dict(**common,nnz=D.nnz,nnz_lu=lu.nnz,assemble_s=t1[0]-tic[0],ordering_s=t2[0]-t1[0],
                  lu_s=t3[0]-t2[0],solve_s=time.perf_counter()-t3[0])
    z0,E0=record(a,f,'empty',D,main,None,None,patches,tic,detail,keep)
    tic=start()
    if rss()+lu.nnz*21/2**20>4700:
        # Bound the extra storage of explicit triangular factors on a busy host.
        print('USING DIRECT SECONDARY FACTORIZATIONS',flush=True)
        direct=True
        del lu
        gc.collect()
    else:
        direct=False
        # With natural elimination and no row interchanges the final product is
        # the exact condensed operator on the support of both material changes.
        L=lu.L[-n:,-n:].toarray();U=lu.U[-n:,-n:].toarray()
        tail=L@U
        del L,U
    for bg,df in patches.items():
        dq=(2j*np.pi*f/3000/ETA)*df
        Dx=(D+dq).tocsc()
        detail=dict(**common,nnz=Dx.nnz,nnz_lu=0,assemble_s=0.,ordering_s=0.,lu_s=0.)
        if direct:
            t3=start()
            lu=splu(Dx[p][:,p].tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
            detail.update(lu_s=time.perf_counter()-t3[0],nnz_lu=lu.nnz,method='direct')
            y=inverse(a.rhs)
        else:
            ss=p[-n:]
            q=dq[ss,:][:,ss].toarray()
            traj=solve(tail+q,tail@main[ss],check_finite=False)
            rhs=np.zeros_like(main)
            rhs[ss]=q@traj
            y=main-inverse(rhs)
            detail.update(schur_check=rel(y[ss],traj))
        detail.update(solve_s=time.perf_counter()-tic[0]-detail['lu_s'])
        record(a,f,bg,Dx,y,z0,E0,patches,tic,detail,keep)
        if direct:del lu
        del Dx,dq,y
        tic=start()

def run(arm,lvl,tones,keep):
    a=Enriched(arm,lvl)
    cache=setup(a,lvl in ('L4','L2r'))
    print('prepared',arm,lvl,a.nd,a.nd-a.nd0,a.build_time,cache[-1],flush=True)
    for f in tones:
        solve_freq(a,cache,f,keep);gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--level',nargs='+',default=['L2p','L4'],choices=['L2p','L4','L2r'])
    p.add_argument('--arm',nargs='+',default=['S1','S2'])
    p.add_argument('--tone',nargs='+',type=int,default=TONES)
    p.add_argument('--fields',action='store_true')
    args=p.parse_args()
    for lvl in args.level:
        for arm in args.arm:run(arm,lvl,args.tone,args.fields)
