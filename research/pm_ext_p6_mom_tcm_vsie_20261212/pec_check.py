"""PEC sphere verification independent of any cavity design or data."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json, pathlib, platform, resource, sys, time
import numpy as np
import scipy
from scipy import linalg as la
from scipy.special import spherical_jn,spherical_yn
from scipy.spatial import ConvexHull
from scipy.sparse.linalg import LinearOperator,eigs
from numpy.linalg import norm
import rwg

ROOT=pathlib.Path(__file__).resolve().parent
DATA=ROOT/'data'
FIGS=ROOT/'figures'
K=2*np.pi
KA=1.3
RADIUS=KA/K
ETA=rwg.ETA

def sphere(level,radius=RADIUS):
    golden=(1+np.sqrt(5))/2
    verts=np.array([np.roll([0,i,j*golden],r) for i in [-1,1] for j in [-1,1] for r in range(3)])
    verts/=np.linalg.norm(verts,axis=1)[:,None]
    faces=ConvexHull(verts).simplices
    for _ in range(level):
        new=list(verts)
        mids={}
        def midpoint(i,j):
            key=tuple(sorted((i,j)))
            if key not in mids:
                p=verts[i]+verts[j]
                mids[key]=len(new)
                new.append(p/norm(p))
            return mids[key]
        fnew=[]
        for a,b,c in faces:
            d,e,f=midpoint(a,b),midpoint(b,c),midpoint(c,a)
            fnew.extend(((a,d,f),(d,b,e),(f,e,c),(d,e,f)))
        verts,faces=np.array(new),np.array(fnew)
    # Consistent outward orientation for optional geometric post-processing.
    bad=np.linalg.det(verts[faces])<0
    faces[bad]=faces[bad,::-1]
    return rwg.Mesh(radius*verts,faces)

def mie(theta,x=KA):
    """x-polarized PEC plane wave. Far field times r exp(jkr) in xz, yz cuts."""
    mu=np.cos(theta)
    pi_prev,pi_n=0.,1.
    s1=np.zeros_like(mu,complex)
    s2=np.zeros_like(mu,complex)
    power=0.
    for n in range(1,21):
        p=x*spherical_jn(n,x)
        q=x*spherical_yn(n,x)
        dp=spherical_jn(n,x)+x*spherical_jn(n,x,True)
        dq=spherical_yn(n,x)+x*spherical_yn(n,x,True)
        a,b=dp/(dp-1j*dq),p/(p-1j*q)
        tau=n*mu*pi_n-(n+1)*pi_prev
        scale=(2*n+1)/(n*(n+1))
        s1+=scale*(a*pi_n+b*tau)
        s2+=scale*(a*tau+b*pi_n)
        power+=(2*n+1)*(abs(a)**2+abs(b)**2)
        if n==1: lambdas=np.array([-q/p,-dq/dp])
        pi_prev,pi_n=pi_n,((2*n+1)*mu*pi_n-(n+1)*pi_prev)/n
    return np.stack((s2,s1))/(1j*K),2*np.pi/K**2*power,lambdas

def far(mesh,I,directions):
    out=[]
    for begin in range(0,len(directions),64):
        d=directions[begin:begin+64]
        J=rwg.plane(mesh,K,-d)@I
        out.append((-1j*K*ETA/(4*np.pi))*(J-d*(J*d).sum(1)[:,None]))
    return np.vstack(out)

def cuts(mesh,I,theta):
    s,c,z=np.sin(theta),np.cos(theta),np.zeros_like(theta)
    e=far(mesh,I,np.column_stack((s,z,c)))
    h=far(mesh,I,np.column_stack((z,s,c)))
    return np.stack((e[:,0]*c-e[:,2]*s,h[:,0]))

def total(mesh,I):
    mu,w=np.polynomial.legendre.leggauss(14)
    phi=np.arange(28)*np.pi/14
    p,u=np.meshgrid(phi,mu)
    s=np.sqrt(1-u**2)
    d=np.stack((s*np.cos(p),s*np.sin(p),u),axis=-1).reshape(-1,3)
    pattern=far(mesh,I,d)
    return (np.sum(abs(pattern)**2,axis=1).reshape(u.shape).mean(1)@w)*2*np.pi

def cm(z,target):
    # Avoid whitening a singular radiation matrix. At ka=1.3 X is invertible.
    n=len(z)
    X,R=z.imag.copy(),z.real.copy()
    if n<=128:
        eigvals=la.eigvals(R,X)
    else:
        lu=la.lu_factor(X)
        op=LinearOperator((n,n),matvec=lambda a:la.lu_solve(lu,R@a),dtype=float)
        eigvals=eigs(op,k=16,which='LM',tol=5e-13,ncv=45,
                     v0=np.random.default_rng(6106).standard_normal(n),return_eigenvectors=False)
    lam=(1/eigvals[abs(eigvals)>1e-8]).real
    return np.array([lam[np.argsort(abs(lam-x))[:3]] for x in target])

def independent_E_check(mesh,I):
    # Apply the independent point-dipole dyadic G dr to each observation.
    # Receiver integral is computed via a 12x12 tensor Gauss triangle chart.
    obs=np.array([[.05,-.01,.01],[.02,.04,.08],[.32,-.04,.11],[-.12,.4,.15]])
    main=rwg.field(mesh,K,obs)@I
    x,w=np.polynomial.legendre.leggauss(12)
    x,w=(x+1)/2,w/2
    v=mesh.vertices[mesh.faces]
    signed=np.r_[0,I][abs(mesh.dof)]*np.sign(mesh.dof)
    check=np.zeros_like(main)
    for u,du in zip(x,w):
        for t,dt in zip(x,w):
            r=v[:,0]*(1-u)+v[:,1]*u*(1-t)+v[:,2]*u*t
            J=np.einsum('fi,fid->fd',signed,r[:,None,:]-v)/2
            dr=obs[:,None,:]-r
            R=norm(dr,axis=-1,keepdims=True)
            d=dr/R
            q=1/(K*R)
            G=np.exp(-1j*K*R)/(4*np.pi*R)
            P=(1-1j*q-q*q)*J+(-1+3j*q+3*q*q)*d*(d*J).sum(-1,keepdims=True)
            check+=(-1j*K*ETA*2*u*du*dt)*(G*P).sum(1)
    return main,check

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**(20 if sys.platform=='darwin' else 10))

def test(level,theta,ref,cs,lam):
    t0,c0=time.perf_counter(),time.process_time()
    m=sphere(level)
    t=time.perf_counter()
    Z=rwg.impedance(m,K)
    assembly=time.perf_counter()-t
    b=rwg.plane(m,K,[[0,0,1]])[0,0]
    t=time.perf_counter()
    I=la.solve(Z,b)
    solve=time.perf_counter()-t
    pattern=cuts(m,I,theta)
    cross=total(m,I)
    extinction=ETA*np.vdot(I,b).real
    modes=cm(Z,lam)
    extra={}
    if level==2:
        extra['Eweak'],extra['Edyadic']=independent_E_check(m,I)
        Z2=rwg.impedance(m,K,order=10,high=True)
        pattern2=cuts(m,la.solve(Z2,b),theta)
        extra['high_far']=pattern2
        extra['quad_rel']=norm(Z-Z2)/norm(Z2)
    h=np.max(norm(np.diff(m.vertices[m.edges],axis=1),axis=-1))
    result=dict(level=level,faces=len(m.faces),edges=len(m.edges),h_over_lambda=h,
                transpose_rel=norm(Z-Z.T)/norm(Z),
                transpose_max_rel=np.max(abs(Z-Z.T))/np.max(abs(Z)),
                linear_rel=norm(Z@I-b)/norm(b),
                far_rel=norm(pattern-ref)/norm(ref),sigma_m2=cross,
                sigma_rel=abs(cross/cs-1),far_power_rel=abs(cross/extinction-1),
                TE1=modes[0].tolist(),TM1=modes[1].tolist(),
                TE1_max_rel=max(abs(modes[0]/lam[0]-1)),
                TM1_max_rel=max(abs(modes[1]/lam[1]-1)),
                Z_MiB=Z.nbytes/(2**20),assemble_wall_s=assembly,solve_wall_s=solve,
                wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0,
                cumulative_peak_MiB=rss())
    if level==2:
        result.update(quadrature_rel=extra['quad_rel'],
            quadrature_far_rel=norm(pattern2-pattern)/norm(pattern2),
            dyadic_E_rel=norm(extra['Eweak']-extra['Edyadic'])/norm(extra['Edyadic']))
    np.savez_compressed(DATA/f'pec_{level}.npz',vertices=m.vertices,faces=m.faces,
                        edges=m.edges,coeff=I,rhs=b,J=rwg.current(m,I),theta=theta,
                        far=pattern,mie=ref,modes=modes,modes_exact=lam,**extra)
    print(json.dumps(result),flush=True)
    return result

def main():
    DATA.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    theta=np.linspace(0,np.pi,181)
    ref,cs,lam=mie(theta)
    print('Reference cross section, characteristic numbers',cs,lam,flush=True)
    results=[]
    for level in range(4):
        results.append(test(level,theta,ref,cs,lam))
    receipt=dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,
            scipy=scipy.__version__,threads=1,ka=KA,sigma_exact=cs,
            TE1_exact=lam[0],TM1_exact=lam[1],results=results)
    (DATA/'pec_results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    assert max(r['transpose_rel'] for r in results)<1e-12
    assert results[-1]['far_rel']<.02
    assert all(y['far_rel']<x['far_rel'] for x,y in zip(results,results[1:]))
    assert results[2]['dyadic_E_rel']<1e-4
    plot(results)

def plot(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,3,figsize=(11,3.35),layout='constrained')
    pal=['#0c4964','#c9542c','#42856a','#6e59a5']
    for j in range(2):
        a=ax[j]
        for idx in (0,2,3):
            d=np.load(DATA/f'pec_{idx}.npz')
            a.plot(np.degrees(d['theta']),abs(d['far'][j])/RADIUS,color=pal[idx],
                   lw=1.7,label=f"{results[idx]['edges']} RWGs")
        a.plot(np.degrees(d['theta']),abs(d['mie'][j])/RADIUS,'--',color='black',lw=1.2,label='PEC Mie')
        a.set(title=['(a)  E-plane','(b)  H-plane'][j],
              xticks=[0,45,90,135,180],xlabel='Scattering angle (deg)',ylabel='Far-field magnitude / radius',xlim=(0,180))
        a.grid(alpha=.18)
    ax[0].legend(frameon=False,fontsize=8)
    a=ax[2]
    for c,key,label in zip(pal,['far_rel','TE1_max_rel','TM1_max_rel'],['Complex field',r'$\lambda_{\mathrm{TE1}}$',r'$\lambda_{\mathrm{TM1}}$']):
        a.loglog([r['edges'] for r in results],[r[key] for r in results],'o-',color=c,label=label,ms=4)
    a.set(title='(c)  Discretization',xlabel='RWG unknowns',ylabel='Relative error')
    a.grid(alpha=.2,which='both')
    a.legend(frameon=False,fontsize=8)
    for ext in ['png','pdf']: fig.savefig(FIGS/f'pec_sphere.{ext}',dpi=200)
    plt.close(fig)


def assembly():
    """Post-selection integration check; no object waves or target labels."""
    import engine as eng
    designs=json.loads((DATA/'selection.json').read_text())['designs']
    rows=[]
    arrays={}
    for nw,ns,width in [(6,10,1),(8,14,2)]:
        for name,config in designs.items():
            tstart,cstart=time.perf_counter(),time.process_time()
            m,b,_=eng.structure(config['g'],nw,ns,width=width)
            mass=eng.RS*rwg.mass(m)
            p,h=eng.grid(5)
            f=rwg.field(m,K,p).reshape(3*len(p),-1)*h**1.5
            active,tune,off=(config[x] for x in ('active','tune','off'))
            key=f'{name}_{nw}_'
            row=dict(arm=name,nw=nw,ns=ns,width=width,M=len(m.edges))
            for tag,order,high in [('base',6,False),('higher',10,True)]:
                t0=time.perf_counter()
                z=rwg.impedance(m,K,order=order,high=high)
                row[tag+'_assemble_s']=time.perf_counter()-t0
                row[tag+'_asym']=eng.rel(z,z.T)
                w=la.solve(z+mass,b)
                zp=la.inv(b.T@w)
                E=f@(w@zp)
                s,i=eng.network(zp,active,tune,off)
                J=eng.jac(eng.hfields(E,i))
                spec=eng.spectrum(J)
                row[tag+'_rank']=int(np.sum(spec>=1))
                row[tag+'_echo_dB']=eng.echo(zp,active,tune,off)
                arrays[key+tag+'_zport']=zp
                arrays[key+tag+'_S']=s
                arrays[key+tag+'_spectrum']=spec
                if not high: z0,zp0,s0,J0,spec0=z,zp,s,J,spec
                else:
                    row.update(Z_rel=eng.rel(z0,z),Zport_rel=eng.rel(zp0,zp),
                               S_rel=eng.rel(s0,s),S_rms=eng.rms(s0-s),
                               J_rel=eng.rel(J0,J),spectrum_rel=eng.rel(spec0,spec))
            row.update(wall_s=time.perf_counter()-tstart,cpu_s=time.process_time()-cstart,
                       peak_MiB=rss())
            rows.append(row)
            eng.dump(DATA/'pec_assembly.json',rows)
            np.savez_compressed(DATA/'pec_assembly.npz',**arrays)
            print(json.dumps(row),flush=True)
            del z,z0,mass,f
    assert max(max(r['base_asym'],r['higher_asym']) for r in rows)<1e-12

def strips():
    """Isolated centered strip, same ideal line-gap functional at each mesh."""
    import engine as eng
    rows=[]
    for ns,width in [(10,1),(14,1),(14,2),(16,2),(20,2),(32,2),(32,3)]:
        t0,c0=time.perf_counter(),time.process_time()
        m,b,_=eng.structure(eng.BASE,ns=ns,kind='single',width=width)
        mass=eng.RS*rwg.mass(m)
        b=b[:,0]
        impedance=[]
        for order,high in [(6,False),(10,True)]:
            Z=rwg.impedance(m,K,order=order,high=high)+mass
            impedance.append(1/(b@la.solve(Z,b)))
        z,u=impedance
        rows.append(dict(ns=ns,width=width,M=len(m.edges),R=z.real,X=z.imag,
                         R_hi=u.real,X_hi=u.imag,quadrature_rel=abs(z/u-1),
                         wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0,peak_MiB=rss()))
    eng.dump(DATA/'pec_strip.json',rows)
    print(json.dumps(rows),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--assembly']: assembly()
    elif sys.argv[1:]==['--strip']: strips()
    elif sys.argv[1:]: raise SystemExit('usage: pec_check.py [--assembly|--strip]')
    else: main()
