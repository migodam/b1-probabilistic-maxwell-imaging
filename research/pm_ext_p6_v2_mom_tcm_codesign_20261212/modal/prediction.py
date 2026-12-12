"""Loaded characteristic-mode prediction of both channels. No target labels."""
from common import *
import design as d
import study

LEVELS=[1,3,6,12,24,48,96,192,'all']
N=5
NOISE=.0002*np.sqrt(len(d.freqs))

def spectrum(J,noise=NOISE):
    scale=.1*np.sqrt(J.shape[1])/noise
    A=np.vstack((J.real,J.imag))*scale
    u,s,vt=la.svd(A,full_matrices=False,check_finite=False)
    return A,s,vt

def scalegram(H):
    H=scale_columns(H)
    return H.conj().T@H

def evaluate(lam,B,E,q,L0,L,source):
    """Given loaded modal couplings, update code or port match without any volume solve."""
    D=B/(1+1j*lam[:,None])
    delta=L-L0[None]
    small=np.eye(12)+delta[:,:,None]*(B.T@D)[None]
    right=np.broadcast_to(2*np.sqrt(50)*source,(len(delta),12,source.shape[1]))
    amplitudes=D[None]@np.linalg.solve(small,right)
    waves=np.eye(source.shape[1])[None]-np.sqrt(50)*((source.T@B.T)[None]@amplitudes)
    F=E[None]@amplitudes
    G=F.reshape(len(L),-1,3,source.shape[1])
    a,b=np.triu_indices(source.shape[1])
    # The reciprocal field overlap uses a transpose, even when modal fields are complex.
    J=-q/2*np.stack([(G[:,:,:,i]*G[:,:,:,j]).sum(axis=2) for i,j in zip(a,b)],axis=1)
    energy=(abs(amplitudes)**2).sum(axis=(0,2))*la.norm(E,axis=0)**2
    return waves[:,a,b].ravel(),J.reshape(-1,G.shape[1]),energy/energy.sum(),F

def compare(Ja,Jb,noise=NOISE):
    A,s,V=spectrum(Ja,noise);H,u,U=spectrum(Jb,noise)
    ra=int((s>=1).sum());rh=int((u>=1).sum())
    # Fraction of hidden sensitivity energy outside the observable active directions.
    miss=1.-(la.norm(H@V[:ra].T)/la.norm(H))**2
    return dict(rA=ra,rB=rh,miss=miss,prA=(s@s)**2/np.sum(s**4),prB=(u@u)**2/np.sum(u**4),
                a1=s[0],b1=u[0],lead_A=s[0]**2/(s@s),lead_H=u[0]**2/(u@u)),A,H,s,u

def collect(box,cfg,f,level,tag,state):
    start=now()
    z,e,G=box.fields(N,full=True)
    # The local dyadic products use local vector components; scalar cell
    # indices are pulled back to the laboratory frame before frequency stacking.
    axis=study.orientation(cfg,f)
    inv=np.argsort(study.turn(N,axis))
    coords=(3*inv[:,None]+np.arange(3)).ravel()
    p=box.f[coords] if axis else box.f
    z,e,G,_=study.rotated((z,e,G,box.q),axis)
    noise=d.SIG*np.sqrt(len(cfg['fs']))
    L=d.loads(cfg,f)
    B=box.b
    if state=='ball':
        x=d.ball(N); xx=np.repeat(x,3)
        U=d.green(N,box.k)
        if axis:U=U[np.ix_(coords,coords)]
        F=la.solve(np.eye(len(U))-U*xx[None],p)
        Z=box.z-box.q*p.T@(xx[:,None]*F)
        z,e=d.material((z,e,G,box.q),x)
    else:
        x=np.zeros(N**3)
        Z,F=box.z,p
    # Independent reference path uses port elimination and the open-circuit volume solver.
    sa,ja,sh,jh=d.deriv(z,e,box.q,L,f)
    ai=d.drive(z,L)[1];hi=d.matched(z,f)[1][:,d.hidden]
    Ha=e[None]@ai;Hh=e@hi
    zr=Z+(B*L[0])@B.T
    R,X=zr.real,zr.imag
    t0=time.perf_counter()
    lam,u=la.eigh(X,R,driver='gvd',check_finite=True)
    eig_s=time.perf_counter()-t0
    ortho=rel(u.T@R@u,np.eye(len(u)))
    res=rel(X@u,(R@u)*lam[None])
    Bt=u.T@B; Em=F@u
    score=la.norm(Em,axis=0)*la.norm(Bt,axis=1)/np.hypot(1,lam)
    order=np.argsort(-score)
    idx=order[:8]
    orient=np.sign(u[np.argmax(abs(u[:,idx]),axis=0),idx])
    U8=u[:,idx]*orient;E8=Em[:,idx]*orient;P8=E8.reshape(-1,3,8)
    pairs=np.triu_indices(8)
    products=np.stack([(P8[:,:,a]*P8[:,:,b]).sum(1) for a,b in zip(*pairs)],axis=1)
    Gp=U8.T@R@U8
    Ge=scalegram(E8)
    Gj=scalegram(products)
    mask=~np.eye(8,dtype=bool)
    # No fitting: all on-axis fields use actual basis currents and source Im(Z).
    rows=[]; arrays={}; trunc=LEVELS if state=='empty' else [12,96,'all']
    for cut in trunc:
        take=order if cut=='all' else order[:cut]
        args=(lam[take],Bt[take],Em[:,take],box.q,L[0])
        S,J,pA,A=evaluate(*args,L,d.PA)
        T,K,pB,H=evaluate(*args,np.full((1,12),d.rest(f)),d.PB)
        short={k:v for k,v in [('arm',tag),('state',state),('level',level),('GHz',f),('cut',cut)]}
        spec,_,_,s,v=compare(J,K,noise)
        rows.append(dict(**short,**spec,err_wave_A=rel(S,sa),err_wave_H=rel(T,sh),
                         err_field_A=rel(A,Ha),err_field_H=rel(H[0],Hh),err_JA=rel(J,ja),
                         err_JH=rel(K,jh),diag_affinity=float(np.sqrt(pA*pB).sum())))
        arrays[f'JA_{cut}']=J;arrays[f'JH_{cut}']=K
    metrics,_,_,svA,svH=compare(ja,jh,noise)
    # Independent central difference through the non-linear material and terminal maps.
    z0,eo=box.zp,p@box.j
    def waves(delta):
        zv,_=d.material((z0,eo,G,box.q),x+delta)
        return d.measure(zv,L),d.unobs(d.matched(zv,f)[0])
    direction=np.random.default_rng(612124).normal(size=len(x))
    direction/=la.norm(direction)
    h=1e-5
    a0,b0=waves(-h*direction);a1,b1=waves(h*direction)
    xA=rel((a1-a0)/(2*h),J@direction)
    xB=rel((b1-b0)/(2*h),K@direction)
    field_s=la.svdvals(Ha.transpose(1,0,2).reshape(len(e),-1))**2
    field_s/=field_s.sum()
    ftag=f'{tag}_{level}_{state}_{int(round(f*1000))}'
    arrays.update(JA=ja,JH=jh,S=sa,T=sh,reconS=S,reconT=T,svA=svA,svH=svH,lam=lam,order=order,score=score,
            coupling=Bt,electric_gram=Ge,power_gram=Gp,product_gram=Gj,fields=E8,currents=U8,
            energy_active=pA,energy_hidden=pB,energy_order=order,field_share=field_s,source=L)
    if state=='empty' and (f==3. or tag in ('E_mobile','D_baseline')):
        arrays.update(vertices=box.m.vertices,faces=box.m.faces,wall=box.wall,
            Jsurf=np.stack([rwg.current(box.m,col) for col in U8.T]),feed=box.b)
    np.savez_compressed(DATA/(ftag+'.npz'),**arrays)
    summary=dict(**rows[-1],M=len(lam),raw_asym=rel(zr,zr.T),ortho=ortho,eig_res=res,eig_s=eig_s,
            dA_rel=xA,dH_rel=xB,max_Gp=float(np.max(abs(Gp[mask]))),
            max_Ge=float(np.max(abs(Ge[mask]))),mean_Ge=float(np.mean(abs(Ge[mask]))),
            max_Gj=float(np.max(abs(Gj[~np.eye(len(Gj),dtype=bool)]))),
            near=int((abs(lam)<=1).sum()),first_field=field_s[0],
            dim99=int(np.searchsorted(np.cumsum(field_s),.99)+1),direct_rankA=metrics['rA'],
            direct_rankH=metrics['rB'],**cost(start))
    print(ftag,summary,flush=True)
    assert max(summary[v] for v in ('err_wave_A','err_wave_H','err_field_A','err_field_H','err_JA','err_JH'))<1e-6
    assert summary['rA']==metrics['rA'] and summary['rB']==metrics['rB']
    return rows,summary

def source_tag(tag,f):
    if tag in ('originalB','D_baseline') and f in (2.7,3.):return 'original'
    if tag=='D_baseline' and f==3.15:return 'originalB'
    return tag

def aggregate(tag,level,state,fs):
    files=[DATA/f'{source_tag(tag,f)}_{level}_{state}_{int(round(f*1000))}.npz' for f in fs]
    reads=[np.load(f) for f in files]
    get=lambda name:np.concatenate([u[name] for u in reads])
    noise=d.SIG*np.sqrt(len(fs))
    ref,A,H,S,T=compare(get('JA'),get('JH'),noise)
    rows=[];values=dict(active=S,hidden=T)
    for cut in (LEVELS if state=='empty' else [12,96,'all']):
        it,a,h,s,t=compare(get(f'JA_{cut}'),get(f'JH_{cut}'),noise)
        ea=la.svdvals(a-A)[0];eh=la.svdvals(h-H)[0]
        rows.append(dict(arm=tag,level=level,state=state,cut=cut,**it,
            err_JA=rel(a,A),err_JH=rel(h,H),gapA=ea,gapH=eh,
            lowA=int((s>=1+ea).sum()),highA=int((s>=1-ea).sum()),
            lowH=int((t>=1+eh).sum()),highH=int((t>=1-eh).sum()),
            direct_rankA=ref['rA'],direct_rankH=ref['rB']))
        values[f'A_{cut}']=s;values[f'H_{cut}']=t
    for u in reads:u.close()
    np.savez_compressed(DATA/f'{tag}_{level}_{state}_combined.npz',**values)
    print('combined',rows[-1],flush=True)
    return rows

def run(cfg,tag,level='main'):
    t0=now()
    kernel_ready()
    info=[];trunc=[];combined=[]
    save(f'{tag}_config.json',cfg)
    fs=cfg.get('fs',[2.7,3.,3.3])
    assert len(fs) in (3,4)
    for f in fs:
        src=source_tag(tag,f)
        if src!=tag:
            previous=json.loads((DATA/f'{src}_config.json').read_text())
            assert cfg['g']==previous['g']
            assert np.array_equal(d.loads(cfg,f),d.loads(previous,f))
            continue
        t=now()
        geometry=study.designs()[study.view(cfg,f)] if 'views' in cfg else cfg['g']
        box=d.Box(geometry,f,level)
        assembly=cost(t)
        for state in ['empty','ball']:
            rows,summary=collect(box,cfg,f,level,tag,state)
            summary['assembly_wall_once_s']=assembly['wall_s']
            summary['assembly_cpu_once_s']=assembly['cpu_s']
            info.append(summary);trunc.extend(rows)
            table(f'{tag}_{level}_check.csv',info);table(f'{tag}_{level}_trunc.csv',trunc)
        del box
    for state in ['empty','ball']:combined.extend(aggregate(tag,level,state,fs))
    table(f'{tag}_{level}_combined.csv',combined);save(f'{tag}_{level}_cost.json',cost(t0))

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'original'
    if name in ['original','originalB']:
        config=d.baseline()
        config['fs']=[2.7,3.,3.3 if name=='original' else 3.15]
        config['circuit'][str(config['fs'][-1])]=[0.,0.,0.,0.,0.,60.]
    elif name in ('fin','kite') or name[:2] in ('C_','D_','E_'):
        arch,arm=(name.split('_') if '_' in name else ('B',name))
        file='choices.json' if arch=='B' else f'candidates_{arch}.json'
        config=json.loads((ROOT.parent/'data'/file).read_text())[arm]
    else: config=json.loads(Path(sys.argv[2]).read_text())
    run(config,name)
