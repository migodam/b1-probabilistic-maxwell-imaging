"""P0-2 acquisition. Axial Galerkin currents on finite balanced strip dipoles.

The inverse algorithm never imports this module. SI units for terminal voltages,
currents and impedances; cavity coordinates in 100 mm units per field.py.
"""
from pathlib import Path
import argparse, json, resource, sys
from time import perf_counter as now, process_time
import numpy as np
from numpy.linalg import norm
from scipy.constants import epsilon_0
from scipy.linalg import lu_factor, lu_solve
from design import D, L0, R, freq, fld, save
from specimens import material, edges
import dyad

OUT=D/'data'/'strip'
TABLES=D/'tables'
P=18
M=fld.M
Z0=50.
F0=freq(L0)
FS=F0*R
ARM=4.5
GAP=.4
W=1.8
THICK=.35
DIV=8
QIND=40.
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)

def _rect_block(xyz,L,p,a,cut,A,B,level):
    """Generalize dyad._Block to different widths per axis via separability."""
    ix,i=A; iy,j=B
    r=dyad._Block.__new__(dyad._Block)
    r.ix,r.iy,r.i,r.j=ix,iy,i,j
    r.same=np.array_equal(ix,iy)
    x=xyz[ix]; y=xyz[iy]
    def axis(z,d):
        return z[:,[0,1,2,d+3]]
    # Select a quadrature resolving the smallest face separation on all axes.
    z=np.vstack((x,y))
    gap=z[:,3:].min()
    for d,l in enumerate(L):
        faces=np.r_[0.,l,z[:,d]-.5*z[:,d+3],z[:,d]+.5*z[:,d+3]]
        dist=np.diff(np.sort(faces))
        gap=min(gap,np.min(dist[dist>5.e-14],initial=gap))
    r.u,r.weights=dyad._nodes(np.array([[*list(L/2),gap]]),L,a,level)
    r.data=[dyad._one_axis(axis(x,d),axis(y,d),L[d],p[d],r.u,a,cut,d,i,j,
                        x.shape==y.shape and np.array_equal(axis(x,d),axis(y,d))) for d in range(3)]
    count=np.prod([len(b[1]) for b in r.data],dtype=np.int64)
    r.dense=count<=min(18_000_000,max(8*len(ix)*len(iy),64))
    r.diag=i==j
    r.pair=[z[0] for z in r.data]
    r.mods=[z[3] for z in r.data]
    r.short=[z[1] for z in r.data]
    if r.diag:
        r.lap=r.short.copy()
        r.lap[i]=r.data[i][2]
    return r

def rectangular(pos,widths,axes,L,k,bg,level=0):
    """Full Ewald tensor of cuboids. Source and test are L2 normalized."""
    w=np.asarray(widths)
    assert w.shape==pos.shape and (w>0).all()
    assert np.all(np.abs(pos-L/2)+w/2<L/2)
    scale=min(L)
    xyz=np.c_[pos,w]/scale
    L=L/scale; k=np.atleast_1d(k)*scale
    K=k*k*bg
    a=min((.19,.152,.215)[level],(1.93,1.64,2.08)[level]/np.sqrt(max(1.,K.real.max())))
    cut=(34.,41.,48.)[level]
    p=[np.arange(int(np.ceil(np.sqrt(cut)*l/(a*np.pi)))+1)*np.pi/l for l in L]
    q=np.ix_(*p)
    qsq=sum(v*v for v in q)
    cubes=(w[:,0]==w[:,1]) & (w[:,1]==w[:,2])
    groups=[]
    for cls in (cubes,~cubes):
        for axis in range(3):
            subset=np.flatnonzero(cls&(axes==axis))
            if len(subset): groups.append((subset,axis))
    blocks=[_rect_block(xyz,L,p,a,cut,A,B,level) for t,A in enumerate(groups) for B in groups[t:]]
    for kval,kk in zip(k,K):
        den=qsq-kk
        if not bg.imag:
            exists=sum((v!=0).astype(np.int8) for v in q)>=2
            den[~exists]=1.
            assert np.min(abs(den))>=1.e-14*abs(kk)
        den=np.exp(-den*a*a)/den
        mat=np.empty((len(xyz),len(xyz)),complex)
        for b in blocks:
            v=b.eval(kval*kval,1/bg,den,q,kk)
            mat[np.ix_(b.ix,b.iy)]=v
            if not b.same:mat[np.ix_(b.iy,b.ix)]=v.T
        yield mat

def layout(x,L,n,spacing="uniform"):
    """Axial PEC pulses in each arm. Last 18 gaps are independent terminals."""
    xyz,a,d,_=fld.basis(len(x),mask=(x>0))
    xyz=xyz[:-P]+(L-L0)/2
    w=np.broadcast_to(a[:-P,None],xyz.shape)
    pol=d[:-P]
    ctr,_,axis=fld.ports()
    ctr=ctr+(L-L0)/2
    I=np.eye(3)[axis]
    wid=np.roll(I,1,axis=1)*W+np.roll(I,2,axis=1)*THICK
    if spacing=="uniform":
        u=GAP/2 + ARM*np.arange(n+1)/n
    elif spacing=="cosine":
        u=GAP/2 + ARM*(1.-np.cos(np.pi*np.arange(n+1)/n))/2
    else:
        raise ValueError(spacing)
    z0=(u[1:]+u[:-1])/2
    segs=np.r_[-z0[::-1],z0,0.]
    segw=np.r_[np.diff(u)[::-1],np.diff(u),GAP]
    co=(ctr[None]+I[None]*segs[:,None,None]/100).reshape(-1,3)
    ww=(wid[None]+I[None]*segw[:,None,None]).reshape(-1,3)/100
    assert np.all(np.max(abs(co-L/2)-ww/2,axis=1)>fld.ROI/2)
    return np.vstack((xyz,co)),np.vstack((w,ww)),np.r_[pol,np.tile(axis,2*n+1)],L

def impedance(raw,x,f,alpha):
    """Eliminate metal arms first, then solve all dielectric currents for unit gap drives."""
    nv=len(x)*3
    arms=slice(nv,len(raw)-P)
    U=raw[arms,arms]
    ag=raw[arms,-P:]
    Ig=-np.linalg.solve(U,ag)
    K=raw[-P:,-P:]+ag.T@Ig
    fac=-1j*(1e3*GAP/(W*THICK))/(2*np.pi*f*1e9*epsilon_0)
    z0=fac*K
    if not nv:return z0,z0,0.,norm(U@Ig+ag)/norm(ag)
    av=raw[arms,:nv]
    vg=raw[:nv,-P:]
    B=vg+av.T@Ig
    G=raw[:nv,:nv]-av.T@np.linalg.solve(U,av)
    ch=np.repeat(x,3)*alpha
    A=np.asfortranarray(-G*ch[:,None])
    A.ravel(order='F')[::nv+1]+=1
    J=lu_solve(lu_factor(A,overwrite_a=True,check_finite=False),ch[:,None]*B,check_finite=False)
    I=-np.linalg.solve(U,av@J+ag)
    rv=J-ch[:,None]*(raw[:nv,:nv]@J+av.T@I+vg)
    rv=np.max(norm(rv,axis=0)/norm(ch[:,None]*B,axis=0))
    ra=np.max(norm(U@I+av@J+ag,axis=0)/norm(ag,axis=0))
    Z=fac*(raw[-P:,-P:]+ag.T@I+vg.T@J)
    assert norm(Z-fac*(K+B.T@J))/norm(Z)<1e-9
    return Z,z0,rv,ra

def reference(n,f=F0,spacing='uniform'):
    z=np.zeros((1,1,1))
    raw=next(rectangular(*layout(z,L0,n,spacing),np.array([np.pi*f/1.49896229]),1+1j/300))
    return impedance(raw,np.array([]),f,1.)[0]

# The fast variation of the local arm current is resolved before any interaction
# is projected on the coupling cells. The terminal current is retained exactly.
FINE=96
def own(L,fs,bg,n=DIV,r=FINE,level=0):
    assert r%n==0 and n<=r
    pos,w,ax,L=layout(np.zeros((1,1,1)),L,r)
    ia=np.arange(0,len(pos),P)
    p=np.kron(np.eye(2*n),np.ones((1,r//n)))/np.sqrt(r/n)
    out=np.zeros((len(fs),P,2*n+1,2*n+1),complex)
    check=0.
    for j in range(P):
        q=j+ia
        for k,a in enumerate(rectangular(pos[q],w[q],ax[q],L,np.pi*np.asarray(fs)/1.49896229,bg,level)):
            z=np.linalg.solve(a[:-1,:-1],np.c_[p.T,a[:-1,-1]])
            B=p@z
            U=np.linalg.inv(B[:,:-1])
            v=U@B[:,-1]
            g=a[-1,-1]-a[-1,:-1]@z[:,-1]+B[:,-1]@v
            h=out[k,j]
            h[:-1,:-1]=U
            h[:-1,-1]=v
            h[-1,:-1]=v
            h[-1,-1]=g
            check=max(check,abs(g-v@np.linalg.solve(U,v)-a[-1,-1]+a[-1,:-1]@z[:,-1])/abs(g))
    assert check<1e-10
    return out,check

def rawset(x,L,fs,bg,selfterms,n=DIV,metal=None,level=0):
    lay=layout(x,L,n)
    if metal:
        from walls import WallBasis
        wb=WallBasis(*lay)
    arms=np.arange(-P*(2*n+1),0,P)
    for j,raw in enumerate(rectangular(*lay,np.pi*np.asarray(fs)/1.49896229,bg,level)):
        if selfterms is not None:
            for h in range(P):
                sl=np.ix_(arms+h,arms+h)
                raw[sl]=selfterms[j,h]
        if metal:wb.add(raw,fs[j],metal)
        yield raw

def match_design(Z):
    """Empty array, at F0. Solve for the driving-point match with other channels loaded."""
    X=np.diag(Z).imag.copy()
    Rin=np.diag(Z).real.copy()
    for j in range(400):
        loads=Rin+2*X/QIND-1j*X
        z=Z+np.diag(loads)
        # Invert only the 16 transmit/receive terminals with finite load.
        eff=1/np.diag(np.linalg.inv(z[:M,:M]))-loads[:M]
        out=Z[M:,M:]-Z[M:,:M]@np.linalg.solve(z[:M,:M],Z[:M,M:])
        eff=np.r_[eff,np.diag(out)]
        assert np.all(eff.real>0) and np.all(eff.imag>0)
        err=np.max(abs(eff-(Rin+1j*X)))
        Rin=.5*(Rin+eff.real)
        X=.5*(X+eff.imag)
        if err<1e-10:break
    assert err<1e-8,err
    # Terminal ideal step down by 2, finite-Q series inductance, line transformer.
    Ls=X/4/(2*np.pi*F0*1e9)
    n=np.sqrt(4*Z0/(Rin+X/QIND))
    return Ls,n

def receive(Z,f,net):
    Ls,n=net
    XL=Ls*2*np.pi*f*1e9
    Zu=(Z*.25+np.diag(XL*(1/QIND-1j)))*n[:,None]*n
    J=np.linalg.solve(Zu[:M,:M]+np.eye(M)*Z0,2*np.eye(M))
    V=Zu[:,:M]@J
    S=V[:M]-np.eye(M)
    T=np.vstack(((S-fld.ZERO*np.eye(M))/fld.GAIN,V[M:]/((1+fld.R)*fld.GAIN)))
    # verify power in external 50-ohm lines against radiated/lost power
    H=(Zu[:M,:M]+Zu[:M,:M].conj().T)*.5
    balance=np.eye(M)-S.conj().T@S-Z0*J.conj().T@H@J
    info=dict(p_error=norm(balance),sym=norm(S-S.T)/norm(S),smax=np.linalg.svd(S,compute_uv=False)[0],
              rmin=np.linalg.eigvalsh((Z+Z.conj().T)*.5)[0],diag_max=np.max(abs(S.diagonal())))
    assert info['p_error']<1e-9 and info['sym']<1e-8 and info['smax']<=1+1e-9,info
    return T,info

def model(condition):
    if condition=='strip': return L0,1+1j/300,None
    if condition=='combo': return edges(.5),1.+0j,'surf300'
    raise ValueError(condition)

def setup(path):
    t0=now();tic=process_time()
    L,bg,_=model('strip')
    fs=np.r_[F0,FS]
    aa,e=own(L,fs,bg)
    z=np.zeros((1,1,1))
    U=next(rawset(z,L,fs[:1],bg,aa[:1]))
    Zc=impedance(U,np.array([]),F0,1.)[0]
    Ls,tr=match_design(Zc)
    Tc,stat=receive(Zc,F0,(Ls,tr))
    assert stat['diag_max']<1e-9
    rows=[]
    for j in range(P):
        rows.append(dict(port=j+1,L_nH=Ls[j]*1e9,R_at_f0_ohm=2*np.pi*F0*1e9*Ls[j]/QIND,
                     transformer=tr[j],Q_ind=QIND,f0_GHz=F0,Zopen_R=Zc[j,j].real,Zopen_X=Zc[j,j].imag))
    fld.save_csv(TABLES/'strip_network.csv',rows)
    save(OUT/'network.npz',Zref=Zc,Ls=Ls,ratio=tr,f0=F0,Tref=Tc,Q_ind=QIND)
    st=now()-t0
    save(path/'own_strip.npz',a=aa[1:],check=e,wall=st)
    row=dict(case='strip',setup_s=st,cpu_s=process_time()-tic,self_schur=e,rss_mib=rss(),**stat)
    fld.save_csv(TABLES/'strip_setup.csv',[row])
    print('nominal setup',st,'s',stat,'L nH',1e9*Ls,'ratio',tr,flush=True)
    t1=now();tic=process_time()
    L,bg,_=model('combo')
    aa,e=own(L,FS,bg)
    st=now()-t1
    save(path/'own_combo.npz',a=aa,check=e,wall=st)
    fld.save_csv(TABLES/'strip_setup.csv',[row,dict(case='combo',setup_s=st,cpu_s=process_time()-tic,self_schur=e,rss_mib=rss())])
    print('shifted setup',st,'s',flush=True)

def acquire(path,case,index):
    dst=OUT/f'{case}_H{index:02d}.npz'
    if dst.exists():
        print('kept',dst.name,flush=True);return
    start=now();tic=process_time()
    x=material('H',index)
    # Reuse instrument-only quantities without consulting any inversion outputs.
    with np.load(path/('own_'+case+'.npz')) as r: aa=r['a']
    with np.load(OUT/'network.npz') as r: net=r['Ls'],r['ratio']
    L,bg,metal=model(case)
    vals=x[x>0]
    rows=[]; T=[]; T0=[];Zs=[];Z0s=[]
    prev=start
    print('start',case,index,len(vals)*3,flush=True)
    for j,A in enumerate(rawset(x,L,FS,bg,aa,metal=metal)):
        built=now()
        Z,Zb,rv,ra=impedance(A,vals,FS[j],fld.loss(FS)[j])
        u,stat=receive(Z,FS[j],net)
        b,blank=receive(Zb,FS[j],net)
        assert max(rv,ra)<1.e-8,(rv,ra)
        T.append(u);T0.append(b);Zs.append(Z);Z0s.append(Zb)
        del A
        elapsed=now()
        rows.append(dict(case=case,object=f'H{index:02d}',tone=j,f_GHz=FS[j],
             n_material=3*len(vals),n_coarse_strip=P*(2*DIV+1),n_fine_strip=P*(2*FINE+1),
             assemble_s=built-prev,solve_s=elapsed-built,total_s=elapsed-prev,rss_mib=rss(),
             material_res=rv,arm_res=ra,**stat,**{'empty_'+k:v for k,v in blank.items()}))
        print(case,index,j,round(elapsed-prev,3),'s',round(rss()),'MiB',rv,ra,flush=True)
        prev=elapsed
    elapsed=now()-start
    save(dst,T=T,T0=T0,Z=Zs,Z0=Z0s,f=FS,wall=elapsed,cpu=process_time()-tic,
         L=L,arm_cells=FINE,coupling=DIV,rss=rss(),logs=json.dumps(rows))
    print('saved',dst.name,'wall',elapsed,'s',flush=True)

def empty_rows():
    empty=[]
    for case in ('strip','combo'):
        with np.load(OUT/f'{case}_H01.npz') as r:
            for j,(f,tb) in enumerate(zip(r['f'],r['T0'])):
                S=fld.cal(tb)
                b=abs(S.diagonal())
                empty.append(dict(case=case,tone=j,ratio=f/F0,f_GHz=f,
                      abs_Sii_max=b.max(),abs_Sii_min=b.min(),RL_min_dB=-20*np.log10(b.max()),
                      RL_med_dB=-20*np.log10(np.median(b)),S_max_sv=np.linalg.svd(S,compute_uv=False)[0]))
    fld.save_csv(TABLES/'strip_empty.csv',empty)

def port_replay(z,t,f,L,n):
    # Work in physical gap currents with the 50 ohm sources referred to the gaps.
    b=n[:M]/2
    zl=(1/QIND-1j)*(2*np.pi*f*1e9*L[:M])
    ig=np.linalg.solve(z[:M,:M]+np.diag(Z0/b**2+4*zl),np.diag(2/b))
    s=np.eye(M)-Z0*ig/b[:,None]
    v=n[M:,None]/2*(z[M:,:M]@ig)
    return (norm(s-fld.cal(t))/norm(s),
            norm(v-(1+fld.R)*fld.GAIN*t[M:])/norm(v))

def summary():
    t0=now()
    empty_rows()
    with np.load(OUT/'network.npz') as n:
        ls=n['Ls']; tr=n['ratio']
    z=[];s=[];replay=[]
    for k in ('strip','combo'):
        for i in range(1,7):
            with np.load(OUT/f'{k}_H{i:02d}.npz') as r:
                z.extend(json.loads(str(r['logs'])))
                s.append(dict(case=k,object=f'H{i:02d}',wall_s=float(r['wall']),cpu_s=float(r['cpu']),
                             peak_rss_mib=float(r['rss'])))
                assert np.allclose(r['f'],FS,rtol=1e-14,atol=0)
                assert np.allclose(r['L'],model(k)[0],rtol=1e-14,atol=0)
                if i==1:base=r['T0']
                for j,(f,Z,T,Zb,Tb) in enumerate(zip(r['f'],r['Z'],r['T'],r['Z0'],r['T0'])):
                    a,b=port_replay(Z,T,f,ls,tr)
                    c,d=port_replay(Zb,Tb,f,ls,tr)
                    e=norm(Tb-base[j])/norm(base[j])
                    replay.append(dict(case=k,object=f'H{i:02d}',tone=j,f_GHz=f,relative_S=a,relative_H1=b,
                                   relative_blank_S=c,relative_blank_H1=d,common_blank=e))
    fld.save_csv(TABLES/'strip_validation.csv',z)
    fld.save_csv(TABLES/'strip_costs.csv',s)
    fld.save_csv(TABLES/'strip_replay.csv',replay)
    print('terminal replay',now()-t0,flush=True)
    assert len(replay)==len(z)==132 and len(s)==12
    assert max(max(v[a] for a in list(v)[4:]) for v in replay)<1.e-8

def diagnostic(path):
    """Independent development cuboid, no test specimen or reconstruction is read."""
    t0=now()
    with np.load(OUT/'network.npz') as r: net=r['Ls'],r['ratio']
    # Use an asymmetric dielectric test body in the interior, away from the strips.
    x=np.zeros((6,6,6))
    x[1:4,1:5,1:4]=5.
    x[2:4,3:5,2:4]=9.
    ix=np.array([0,5,10])
    fs=FS[ix]
    # The rectangular implementation must reduce exactly to the isotropic one.
    p,a,d,L=fld.basis(2)
    b=fld.cavity(2,300,f=fs)
    z=rectangular(p,np.broadcast_to(a[:,None],p.shape),d,L,np.pi*fs/1.49896229,1+1j/300)
    rows=[]
    for f,ref,trial in zip(fs,b,z):
        rows.append(dict(f_GHz=f,relative=norm(ref-trial)/norm(ref)))
    assert max(r['relative'] for r in rows)<1e-10
    fld.save_csv(TABLES/'strip_cubes.csv',rows)
    vals=x[x>0]
    out=[];cost=[];cache={}
    def test(case,n,r,level=0):
        key=(case,n,r,level)
        if key in cache:return cache[key]
        start=now();cpu=process_time()
        L,bg,metal=model(case)
        if n==DIV and r==FINE and level==0:
            with np.load(path/f'own_{case}.npz') as d:
                st=d['a'][ix];err=float(d['check'])
        else: st,err=own(L,fs,bg,n,r,level)
        result=[]
        for j,A in enumerate(rawset(x,L,fs,bg,st,n,metal,level)):
            Z,Zb,rv,ra=impedance(A,vals,fs[j],fld.loss(fs)[j])
            assert max(rv,ra)<1.e-8
            T,_=receive(Z,fs[j],net)
            T0,_=receive(Zb,fs[j],net)
            result.append(dict(Z=Z,raw_S=fld.cal(T),raw_blank=fld.cal(T0),diff_S=fld.cal(T)-fld.cal(T0),
                               diff_H1=T[M:]-T0[M:]))
        cost.append(dict(case=case,n_coupling=n,n_arm=r,level=level,wall_s=now()-start,cpu_s=process_time()-cpu,
                         rss_mib=rss(),self_schur=err))
        fld.save_csv(TABLES/'strip_mesh_time.csv',cost)
        print('mesh',case,n,r,level,'seconds',cost[-1]['wall_s'],flush=True)
        cache[key]=result
        return result
    def variation(case,tag,a,b):
        x0=test(case,*a);x1=test(case,*b)
        for j in range(len(fs)):
            out.append(dict(case=case,change=tag,f_GHz=fs[j],n0=a[0],n1=b[0],fine0=a[1],fine1=b[1],
                      level0=a[2],level1=b[2],**{k:norm(x0[j][k]-v)/norm(v) for k,v in x1[j].items()}))
        fld.save_csv(TABLES/'strip_mesh.csv',out)
    for case in ('strip','combo'):
        variation(case,'coupling',(4,FINE,0),(8,FINE,0))
        variation(case,'coupling',(8,FINE,0),(16,FINE,0))
    variation('strip','arm',(8,48,0),(8,FINE,0))
    variation('strip','arm',(8,FINE,0),(8,144,0))
    variation('strip','integration',(8,FINE,0),(8,FINE,1))
    total=now()-t0
    fld.save_csv(TABLES/'strip_mesh_elapsed.csv',[dict(inclusive_wall_s=total)])
    print('mesh total',total,flush=True)

def subdivision():
    """Tile one physical feed gap with cubes. Two extra probes resolve mutual signs."""
    t0=now();cpu=process_time()
    a=.05/100
    p=np.array([L0/2+[.204,-.081,-.069],L0/2+[.208,-.074,-.072],L0/2+[.219,-.083,-.067]])
    d=np.arange(3)
    dims=np.array([[8,36,7],[2,5,3],[3,2,4]])
    w=dims*a
    cent=[];pol=[];proj=[]
    for i,(ctr,shape) in enumerate(zip(p,dims)):
        sub=np.indices(shape).reshape(3,-1).T
        cent.extend(ctr+(sub+.5-shape*.5)*a)
        pol.extend([i]*len(sub))
        proj.extend([np.eye(3)[i]/np.sqrt(len(sub))]*len(sub))
    proj=np.asarray(proj)
    fs=FS[[0,5,10]]
    k=np.pi*fs/1.49896229
    coarse=rectangular(p,w,d,L0,k,1.+1j/300)
    fine=dyad.operators(np.asarray(cent),a,np.asarray(pol),L0,k,1.+1j/300,level=1)
    rows=[]
    for f,z,r in zip(fs,coarse,fine):
        v=proj.T@r@proj
        mask=~np.eye(3,dtype=bool)
        rows.append(dict(f_GHz=f,n_gap=2016,n_all=len(proj),abs_gap=abs(z[0,0]-v[0,0]),
                     relative=norm(z-v)/norm(v),mutual_relative=norm((z-v)[mask])/norm(v[mask]),
                     cpu_elapsed=process_time()-cpu,wall_elapsed=now()-t0,peak_rss_mib=rss()))
    fld.save_csv(TABLES/'strip_subdivision.csv',rows)
    print('subdivision',rows,flush=True)

def preliminary(path):
    """Replay only the empty-instrument spatial-resolution comparisons."""
    rows=[]
    for spacing,sizes in [('uniform',[2,4,8,16,24,32,48]), ('cosine',[4,8,12,16,24,32])]:
        for n in sizes:
            t=now()
            z=reference(n,spacing=spacing)
            rows.append(dict(condition='empty_array',cells_per_arm=n,arm_spacing=spacing,n_tones=1,
                        wall_s=now()-t,peak_rss_mib=rss(),first_X_ohm=z[0,0].imag))
    for n in [32,64,128]:
        p,w,ax,L=layout(np.zeros((1,1,1)),L0,n)
        ix=np.arange(0,len(p),P)
        t=now()
        for raw in rectangular(p[ix],w[ix],ax[ix],L,np.pi*FS/1.49896229,1+1j/300):
            pass
        rows.append(dict(condition='empty_single',cells_per_arm=n,arm_spacing='uniform',n_tones=len(FS),
                    wall_s=now()-t,peak_rss_mib=rss()))
    fld.save_csv(path/'strip_preliminary_replay.csv',rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['setup','strip','combo','check','subdivision','preliminary','summary'])
    parser.add_argument('--work',type=Path,default=D/'strip_tmp')
    parser.add_argument('--cases',nargs='+',type=int,default=list(range(1,7)))
    args=parser.parse_args()
    if args.step!='summary': args.work.mkdir(parents=True,exist_ok=True)
    if args.step=='setup':setup(args.work)
    elif args.step=='check':diagnostic(args.work)
    elif args.step=='subdivision':subdivision()
    elif args.step=='preliminary':preliminary(args.work)
    elif args.step=='summary':summary()
    else:
        for i in args.cases:acquire(args.work,args.step,i)
if __name__=='__main__':main()
