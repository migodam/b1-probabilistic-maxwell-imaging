"""PL-TCM at the first actual code, simultaneous complex load and source updates."""
from assembly import *
import csv
CUTS=(1,3,6,12,24,48,96,192)
TAGS=(*map(str,CUTS),'all','diagonal','fixedR','direct')
CHAN=(0,1,2,3)
C=np.eye(12)
def split(J):
    return np.vstack([J.real,J.imag])
def scaled(J,weights,noise):
    assert J.shape[0]==len(weights)*10
    return split(J*np.repeat(np.sqrt(weights),10)[:,None])*(.1*np.sqrt(J.shape[1])/noise)
def proj(A):
    a=A.reshape(len(A),N,N,N)
    l=a[:,:,:,:N//2];r=a[:,:,:,N//2:][:,:,:,::-1]
    return ((l-r)/np.sqrt(2)).reshape(len(A),-1),((l+r)/np.sqrt(2)).reshape(len(A),-1)
def gram(E):
    W=E/np.maximum(la.norm(E,axis=0),1e-30)
    return W.conj().T@W
def upper(A):
    ix=np.triu_indices(A.shape[-1])
    return A[:,ix[0],ix[1]].ravel()
def delta_apply(D,P,L0,L,src):
    """The only dense inverses per code have size 12 x 12."""
    Y=P.T@D
    small=C[None]+(L-L0)[:,:,None]*Y[None]
    right=np.linalg.solve(small,2*np.sqrt(50)*src)
    return D@right,np.linalg.cond(small)
def compute(E,jc,q):
    e=E@jc
    g=e.reshape(len(jc),-1,3,jc.shape[-1])
    a,b=np.triu_indices(jc.shape[-1])
    deriv=-.5*q*np.stack([np.sum(g[:,:,:,r]*g[:,:,:,t],axis=2) for r,t in zip(a,b)],axis=1)
    return deriv.reshape(-1,g.shape[1]),e
def eval_cut(E,P,D,q,L0,L,src,gain):
    coeff,cond=delta_apply(D,P,L0,L,src)
    i=P.T@coeff
    s=(np.eye(src.shape[2])-np.sqrt(50)*src.transpose(0,2,1)@i)*gain**2
    jac,fields=compute(E,coeff*gain,q)
    return upper(s),jac,fields,i,coeff,cond
def diagonal(E,coeff,q,gain):
    a,b=np.triu_indices(coeff.shape[-1])
    ea=E.reshape(-1,3,E.shape[1])
    self_product=(ea*ea).sum(1)
    w=(coeff[:,:,a]*coeff[:,:,b]).transpose(0,2,1)
    return -.5*q*gain**2*w.reshape(-1,E.shape[1])@self_product.T
def gram_arrays(U,E,R):
    m=E.shape[1];h=E.reshape(-1,3,m);a,b=np.triu_indices(m)
    pp=(h[:,:,a]*h[:,:,b]).sum(1)
    return U.T@R@U,gram(E),gram(pp)
def offdiag(G):return float(abs(G[~np.eye(len(G),dtype=bool)]).max())
def rawsolve(Z,B,F,load,src,gain):
    zl=Z+(B*load)@B.T
    J=la.solve(zl,2*np.sqrt(50)*B@src,overwrite_a=True,check_finite=False)
    s=(np.eye(len(src.T))-np.sqrt(50)*src.T@(B.T@J))*gain**2
    return upper(s[None]),F@J*gain,J
def current_resid(Z,B,JL,L,src):
    rhs=2*np.sqrt(50)*B@src
    err=Z@JL+B@(L[:,None]*(B.T@JL))-rhs
    return la.norm(err)/la.norm(rhs)
def finite(Z,B,F,e,z,f,q,L,ix,gain,drive,J):
    """Exact rank-three voxel scatterer + open-circuit reaction, two signs."""
    a=(N//2+1)*N**2+(N//2-1)*N+(N//2+1)
    local=slice(3*a,3*a+3)
    fm=F[local];illum=e[local]
    # Solve for the three extra surface responses at zero incremental port current.
    u=la.solve(Z,np.column_stack((fm.T,B)),check_finite=False)
    t=u[:,:3]-u[:,3:]@z@(B.T@u[:,:3]); k=2*np.pi*f/3
    h=.24/N;y=k*h*(3/(4*np.pi))**(1/3)
    gself=((2/3)*(np.cos(y)+y*np.sin(y))-1-1j*(k*h)**3/(6*np.pi))
    g=np.eye(3)*gself+q*fm@t
    def wave(delta):
        zm=z-q*delta*illum.T@la.solve(np.eye(3)-delta*g,illum)
        return upper(drive(zm,L,ix)[0])*gain**2
    step=.001
    diff=(wave(step)-wave(-step))/(2*step)
    diff2=(wave(.5*step)-wave(-.5*step))/step
    return a,rel(diff,J[:,a]),rel((4*diff2-diff)/3,J[:,a]),diff,diff2
def routesource(ix):
    return C[ix].transpose(0,2,1)
def paths(name,f):
    stem=name+'_'+freqstr(f)
    return DATA/(stem+'.npz'),DATA/(stem+'.json'),SCR/(stem+'_spectral.npz')
def calculate(name,f,case):
    start=d.clock()
    file,rec,matrices=paths(name,f)
    L,ix,weights,noise,gain,drive,rest=case
    src=routesource(ix);L0=L[0]
    with np.load(prepare(name,f)) as z0:
        Z,F,B,z,e,q=[z0[k] for k in ('Z','F','B','zp','e','q')]
        wall,faces,vertices=(z0[k] for k in ('wall','faces','vertices'))
    q=complex(q)
    loaded=Z+(B*L0)@B.T
    X,R=loaded.imag,loaded.real
    eig=d.clock()
    lam,U=la.eigh(X,R,driver='gvd')
    eigcost=d.runtime(eig)
    ortho=rel(U.T@R@U,np.eye(len(U)))
    residual=rel(X@U,(R@U)*lam)
    P=U.T@B;E=F@U;D=P/(1+1j*lam[:,None])
    score=la.norm(E,axis=0)*la.norm(D,axis=1)
    order=np.argsort(-score);best=order[:8]
    signs=np.sign(U[np.argmax(abs(U[:,best]),axis=0),best])
    U8=U[:,best]*signs;E8=E[:,best]*signs
    Gp,Ge,Gj=gram_arrays(U8,E8,R)
    mesh=rwg.Mesh(vertices,faces)
    Jsurf=np.stack([rwg.current(mesh,u) for u in U8.T])
    sm,ip=drive(z,L,ix)
    exactS=upper(sm)*gain**2
    exactJ=d.jac(e,ip*gain,q)
    exactH=e@ip*gain
    exactj=scaled(exactJ,weights,noise)
    arrays={'direct':exactj}
    save=dict(vertices=vertices,faces=faces,wall=wall,currents=U8,fields=E8,centroid=Jsurf,
              power_gram=Gp,field_gram=Ge,product_gram=Gj,lam=lam,coupling=P,score=score,order=order,
              L=L,ix=ix,weight=weights,noise=noise,gain=gain,q=q,z=z,e=e,first=L0,
              directS=exactS,directI=ip)
    summary=dict(name=name,GHz=f,M=len(U),raw_asym=rel(Z,Z.T),ortho=ortho,eig_res=residual,
                 eig_sec=eigcost['sec'],eig_cpu=eigcost['cpu'],near=int((abs(lam)<=1).sum()),
                 power_corr=offdiag(Gp),field_corr=offdiag(Ge),product_corr=offdiag(Gj),
                 min_RL=float(L.real.min()),max_delta_R=float(abs(L.real-L0.real).max()),
                 max_delta_X=float(abs(L.imag-L0.imag).max()),wmin=weights.min(),wmax=weights.max())
    trunc=[]
    for tag in (*map(str,CUTS),'fixedR','all'):
        take=order[:int(tag)] if tag.isdigit() else slice(None)
        proposed=L if tag!='fixedR' else L0.real+1j*L.imag
        S,J,fields,currents,amp,cond=eval_cut(E[:,take],P[take],D[take],q,L0,proposed,src,gain)
        A=scaled(J,weights,noise)
        arrays[tag]=A
        trunc.append(dict(name=name,GHz=f,cut=tag,wave=rel(S,exactS),current=rel(currents,ip),
                          field=rel(fields,exactH),jac=rel(A,exactj),cond=cond.max()))
        if tag=='all':
            for key,arr in [('wave',S),('port',currents),('field',fields),('Jacobian',A)]:
                summary[key]=rel(arr,{'wave':exactS,'port':ip,'field':exactH,'Jacobian':exactj}[key])
            summary['max_cond']=float(cond.max())
            save.update(reconS=S,reconI=currents,EmD=E@D)
            off=diagonal(E,amp,q,gain)
            arrays['diagonal']=scaled(off,weights,noise)
            summary['diagonal_error']=rel(arrays['diagonal'],exactj)
            limited=amp[:,best]*signs[None,:,None]
            save['leading_coeff']=limited
            strength=np.sum(abs(amp)**2*weights[:,None,None],axis=(0,2))*la.norm(E,axis=0)**2
            save['strength']=strength
            summary['top8_share']=strength[best].sum()/strength.sum()
            summary['diag_coherence']=float(la.norm(off)/la.norm(exactJ))
    coeff=amp
    # RMS driven RWG current density and electric field across all physical feeds,
    # weighted by scheduled dwell. The frequency index is held fixed.
    drive_amp=(coeff*np.sqrt(weights/weights.sum())[:,None,None]*gain/2)
    drive_j=(U@drive_amp).transpose(1,0,2).reshape(len(U),-1)
    drive_density=np.stack([rwg.current(mesh,j) for j in drive_j.T])
    drive_energy=np.sum(abs(drive_density)**2,axis=(0,2))
    roi_energy=np.sum(abs(fields.reshape(len(weights),-1,3,4))**2*weights[:,None,None,None],axis=(0,2,3))/(weights.sum()*4)
    active_rms=(np.eye(12)[ix]*weights[:,None,None]).sum((0,1))/weights.sum()
    save.update(rms_surface=np.sqrt(drive_energy),rms_electric=np.sqrt(roi_energy)/(.24/N)**1.5,
               active_share=active_rms,ref_active=ix[0])
    # Two independent loaded solves. The second maximizes the changed real port termination.
    changed=np.argmax(la.norm(L.real-L0.real,axis=-1))
    raw=[]
    for k in (0,changed):
        wave,field,js=rawsolve(Z,B,F,L[k],src[k],gain)
        modeled=U@coeff[k]
        raw.append([rel(S.reshape(len(L),-1)[k],wave),rel(fields[k],field),rel(modeled,js),
                    current_resid(Z,B,modeled,L[k],src[k])])
    summary['changed']=int(changed)
    for key,val in zip(['raw_wave','raw_field','raw_rwg','raw_resid'],np.max(raw,axis=0)):summary[key]=val
    a,fd,rich,f1,f2=finite(Z,B,F,e,z,f,q,L,ix,gain,drive,J)
    summary.update(voxel=a,difference=fd,richardson=rich)
    # Participation in the full twelve-port current and the weighted ROI fields.
    currents16=(currents*np.sqrt(weights)[:,None,None]).transpose(1,0,2).reshape(12,-1)
    H16=(fields*np.sqrt(weights)[:,None,None]).transpose(1,0,2).reshape(3*N**3,-1)
    for kind,base in [('port',currents16),('roi',H16)]:
        singular=la.svdvals(base)
        shape=singular**2/(singular@singular)
        save[kind+'_spectrum']=singular
        summary[kind+'_d99']=int(np.searchsorted(np.cumsum(shape),.99)+1)
        summary[kind+'_pr']=1/(shape@shape)
        summary[kind+'_first']=shape[0]
    save.update(raw=np.array(raw),diff=f1,half_diff=f2,jvoxel=J[:,a])
    if np.isclose(f,3.):
        hidden=C[:,d.hidden][None]
        ll=np.full((1,12),rest,complex)
        hS,hJ,hfield,hi,_,_=eval_cut(E,P,D,q,L0,ll,hidden,1.)
        hdir=2*np.sqrt(50)*la.inv(z+rest*C)[:,d.hidden]
        trueHS=upper((np.eye(8)-np.sqrt(50)*hidden[0].T@hdir)[None])
        trueHJ=d.jac(e,hdir[None],q)
        assert rel(hJ,trueHJ)<1e-8 and rel(hS,trueHS)<1e-8
        save.update(hiddenS=hS,directHS=trueHS,matched=rest)
        summary.update(hidden_wave=rel(hS,trueHS),hidden_jac=rel(hJ,trueHJ))
        arrays['hidden']=split(hJ)*(.1*N**1.5/noise)
    else:summary.update(hidden_wave='',hidden_jac='')
    assert max(summary[k] for k in ('Jacobian','wave','field','port','raw_wave','raw_field','raw_rwg'))<1e-8
    np.savez_compressed(file,**save)
    np.savez(matrices,**arrays)
    d.table(rec.with_name(rec.stem+'_trunc.csv'),trunc)
    summary.update(d.runtime(start))
    d.dump(rec,summary)
    print(name,f,summary['Jacobian'],summary['richardson'],round(summary['sec'],3),summary['MiB'],flush=True)
    return summary

