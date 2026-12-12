"""Driven port-loaded CM expansion, secular checks, and direct VSIE audit."""
from inversion import *

def modal_coeff(lam,bt,delta):
    # bt = modal coupling to ports (modes by 12), reference is loaded code 0
    pre=bt/(1+1j*lam[:,None])
    y=bt.T@pre
    v=np.linalg.solve(np.eye(12)[None,:,:]+delta[:,:,None]*y[None],np.broadcast_to(2*np.sqrt(50.)*AUX,(len(delta),12,4)))
    return pre[None]@v
def pack_h(q):
    return q.reshape(len(q),-1,3,4)
def singular_jac(h):
    return real(jac(h))*(.1*np.sqrt(h.shape[1])/SIG)
def secular(R,X,B,q,lam):
    # Complex evaluation point avoids real poles.
    z=.37+.72j;dx=np.diag(np.linspace(-21,32,8));dr=.2*np.eye(8)
    M=X-z*R;d=dx-z*dr
    def signed_log(m):
        lu,piv=la.lu_factor(m)
        diag=np.diag(lu)
        assert np.all(np.isfinite(diag)) and np.all(abs(diag)>0)
        swaps=int(np.count_nonzero(piv!=np.arange(len(lu))))
        return (-1)**swaps*np.prod(diag/abs(diag)),np.log(abs(diag)).sum()
    a,l=signed_log(M+B@d@B.T);b,p=signed_log(M)
    via=a/b*np.exp(l-p)
    small=la.det(np.eye(8)+d@B.T@la.solve(M,B))
    bt=q.T@B
    smallmode=la.det(np.eye(8)+d@(bt.T@(bt/(lam[:,None]-z))))
    # One simple branch, derivative for simultaneous dR,dX, nearest eigenvalue.
    gap=np.minimum(np.r_[np.inf,np.diff(lam)],np.r_[np.diff(lam),np.inf])
    score=(bt**2).sum(1)/(1+abs(lam))
    ind=int(np.argmax(np.where((gap>1e-4)&(abs(lam)<20),score,0.)))
    v=lam[ind];der=bt[ind]@(dx-v*dr)@bt[ind]
    h=min(1e-4,.0003*gap[ind]/max(abs(der),1e-7))
    def near(s):
        vals=la.eigvalsh(X+s*B@dx@B.T,R+s*B@dr@B.T,subset_by_value=[v-gap[ind]*.45,v+gap[ind]*.45])
        assert len(vals)==1
        return vals[0]
    fd=(near(h)-near(-h))/(2*h)
    return dict(det_rel=float(abs(via/small-1)),det_modal_rel=float(abs(smallmode/small-1)),
                lam=v,gap=gap[ind],step=h,slope=der,fd=fd,slope_rel=abs(fd/der-1))

def verify(ch,m,d,runall):
    t=time.perf_counter()
    z,e,g=m
    n=round((len(e)/3)**(1/3))
    p=perm(d['active']);b=ch.b[:,p]
    ell=loads(d['off'],d['tune'])
    x=np.random.default_rng(651).uniform(.05,.9,n**3);xx=np.repeat(x,3)
    dx=np.random.default_rng(622).normal(size=len(x));ep=2e-5
    ts=time.perf_counter()
    zt,ec=material(*m,x)
    s,ii=network(zt,*oper(d));u=hfields(ec,ii)
    reuse=time.perf_counter()-ts
    j=jac(u)
    f=lambda a:upper(predict(m,x+a*dx,*oper(d)))
    fd=rel((f(ep)-f(-ep))/(2*ep),j@dx)
    F=ch.f;G=green(n);I=np.eye(len(G))
    errors=[];times=[]
    for k in (range(len(ell)) if runall else (0,7,19)):
        ts=time.perf_counter()
        mat=np.block([[ch.z+(b*ell[k])@b.T, -Q*F.T*xx[None]],[-F,I-G*xx[None]]])
        rhs=np.vstack([2*np.sqrt(50.)*b[:,:4],np.zeros((len(F),4))])
        sol=la.solve(mat,rhs)
        direct=np.eye(4)-np.sqrt(50.)*(b[:,:4].T@sol[:len(b)])
        times.append(time.perf_counter()-ts)
        errors.append([rel(direct,s[k]),rel(sol[len(b):],u[k].reshape(-1,4)),rel(mat@sol,rhs)])
    err=np.max(errors,axis=0)
    # Independent finite admittance update including active impedances.
    us=la.inv(z+np.diag(ell[0][np.argsort(p)]))
    gf=g+Q*e@us@e.T
    direct=G+Q*F@la.solve(ch.z+(b*ell[0])@b.T,F.T)
    dg=la.svdvals(gf-g)
    return dict(fd_jac=fd,direct_wave=err[0],direct_field=err[1],direct_res=err[2],G_loaded=rel(gf,direct),
                feedback_rank=int(sum(dg>dg[0]*1e-10)),reuse_s=reuse,
                direct_s=sum(times),direct_codes=len(times),check_s=time.perf_counter()-t)
def arm(name,d,compressed=False):
    t=time.perf_counter();c=time.process_time()
    ch=Chamber(d['g']) if compressed else Chamber(d['g'],8,14,2)
    if d.get('extra',0):
        bp=ch.b[:,d['active']]
        ch.z += 1j*d['extra']*(bp@bp.T)
        ch.lu=la.lu_factor(ch.z)
        ch.w=la.lu_solve(ch.lu,ch.b)
        ch.zp=la.inv(ch.b.T@ch.w)
        ch.j=ch.w@ch.zp
    model0=ch.fields(5,True)
    z,e,g=model0
    p=perm(d['active']);b=ch.b[:,p]
    ell=loads(d['off'],d['tune']);delta=ell-ell[0]
    zref=ch.z+(b*ell[0])@b.T
    R=zref.real;X=zref.imag
    ts=time.perf_counter()
    l,q=la.eigh(X,R,driver='gvd')
    eigcost=time.perf_counter()-ts
    eigerr=rel(X@q,(R@q)*l)
    ortho=rel(q.T@R@q,np.eye(len(l)))
    bt=q.T@b; em=ch.f@q
    s,ii=network(z,*oper(d))
    h=hfields(e,ii)
    true=singular_jac(h);sv=la.svdvals(true)
    # Priority fixed before reading any material fields. Only empty port-to-ROI response.
    score=la.norm(em,axis=0)*la.norm(bt,axis=1)/np.hypot(1,l)
    order=np.argsort(-score)
    trunc=[]
    for n in [1,3,6,12,24,48,96,192,len(l)]:
        keep=order[:n]
        co=modal_coeff(l[keep],bt[keep],delta)
        ht=pack_h(em[:,keep][None]@co)
        v=singular_jac(ht)
        value=la.svdvals(v); bound=la.svdvals(v-true)[0]
        trunc.append(dict(arm=name,n=n,wave_field=rel(ht,h),jac=rel(v,true),
               rank=int(sum(value>=1)),lower=int(sum(value-bound>=1)),upper=int(sum(value+bound>=1)),
               bound=bound,sv_rel=rel(value,sv)))
    sm=np.eye(4)-np.sqrt(50.)*(bt[order,:4].T[None]@co)
    # Direct eigenvalues of another code tested in the reference secular pencil.
    b2=b[:,4:]
    dX=delta[1,4:].imag
    l2=la.eigvalsh(X+(b2*dX)@b2.T,R,subset_by_value=(-12.,12.))
    roots=[]
    for lam in l2:
        if min(abs(l-lam))<1e-6:continue
        mat=np.eye(8)+dX[:,None]*(bt[:,4:].T@(bt[:,4:]/(l-lam)[:,None]))
        roots.append((lam,min(abs(l-lam)),la.svdvals(mat)[-1]))
    other=max(roots,key=lambda r:r[1]) if roots else [None]*3
    leading=order[:8]
    a=modal_coeff(l,bt,delta)
    modalE=(la.norm(em,axis=0)*np.sqrt(np.sum(abs(a)**2,axis=(0,2))))**2
    ff=la.svdvals(h.transpose(1,2,0,3).reshape(-1,len(CODES)*4))
    share=ff**2/(ff@ff)
    # Actual mode currents and complex fields (fix sign for drawing only)
    v=q[:,leading].copy()
    v*=np.sign(v[np.argmax(abs(v),axis=0),np.arange(len(leading))])
    axis=np.linspace(-.12,.12,47)
    plane=np.vstack([np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],axis=1) for x,y in [np.meshgrid(axis,axis)]])
    field=(rwg.field(ch.m,K,plane).reshape(-1,len(q))@v[:,:3]).reshape(len(axis),len(axis),3,3)
    np.savez_compressed(OUT/f'modes_{name}.npz',lam=l,order=order,coupling=bt,score=score,modalE=modalE,
         coeff=v,eigfield=em[:,leading],js=np.stack([rwg.current(ch.m,col) for col in v.T]),field=field,axis=axis,
         vertices=ch.m.vertices,faces=ch.m.faces,wall=ch.wall,sv=sv,modal_sv=value,H=h,field_share=share,schur=sm)
    stats=dict(arm=name,m=len(l),minR=la.eigvalsh(R,subset_by_index=[0,0])[0],n_bright=int(sum(abs(l)<=1)),
        algebra=eigerr,ortho=ortho,loading_rank=int(np.linalg.matrix_rank(np.diag(delta[1,4:]))),
        wave_rel=rel(sm,s),field_rel=rel(ht,h),jac_rel=rel(singular_jac(ht),true),rank=int(sum(sv>=1)),
        anchor_lam=l[leading[:3]],dominant_field=share[0],field99=int(np.searchsorted(np.cumsum(share),.99)+1),
        field_pr=1/(share@share),root=other,**secular(R,X,b2,q,l),**verify(ch,model0,d,compressed),
        eig_s=eigcost,wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c,peak_MiB=rss())
    print(stats,flush=True)
    assert stats['direct_wave']<1e-9 and stats['fd_jac']<1e-6 and stats['wave_rel']<1e-7 and stats['rank']==trunc[-1]['rank']
    return stats,trunc
def run():
    results=[];rows=[]
    for name,d in setup().items():
        r,tab=arm(name,d)
        results.append(r);rows.extend(tab)
        dump(OUT/'modes.json',results);table(OUT/'trunc.csv',rows)
    # Time direct vs reuse for ALL 20 conditions on a small independent block.
    d=setup()['closed'];ch=Chamber(d['g'])
    dump(OUT/'direct20.json',verify(ch,ch.fields(5,True),d,True))

def matched():
    r=json.loads((OUT/'calibration.json').read_text())['chosen']
    d=dict(setup()[r['layout']],active=list(map(int,r['active'].split('-'))),off=r['offset'],extra=r['d_active'])
    stats,tab=arm('cal',d)
    assert stats['rank']==r['rank']
    dump(OUT/'cal_modal.json',stats)
    table(OUT/'cal_modal_trunc.csv',tab)

if __name__=='__main__':
    if '--matched' in sys.argv:matched()
    else:run()
