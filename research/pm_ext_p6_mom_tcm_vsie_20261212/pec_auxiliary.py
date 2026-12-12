"""Extra PEC scattering check. RWG equivalent currents on an interior support.
Enforce the PEC boundary on the *actual* sphere, fit only incident tangential data.
No Mie values enter the solution. These are not physical surface currents.
"""
from pec_check import (sphere, mie, far, rss, K, KA, RADIUS, ETA, DATA, rwg,
                       np, norm, la, json, time)

def frame(mu,phi):
    s=np.sqrt(1-mu*mu)
    n=np.stack((s*np.cos(phi),s*np.sin(phi),mu),axis=-1).reshape(-1,3)
    t=np.stack((mu*np.cos(phi),mu*np.sin(phi),-s),axis=-1).reshape(-1,3)
    return n,np.stack((t,np.cross(n,t)),axis=1)

def points(n):
    mu,w=np.polynomial.legendre.leggauss(n)
    phi,u=np.meshgrid(np.arange(2*n)*np.pi/n,mu)
    return *frame(u,phi),np.sqrt(np.repeat(w,2*n))

def elsewhere(m):
    q=np.arange(m)+.5
    return frame(1-2*q/m,np.pi*(3-np.sqrt(5))*q+.11)

D=np.array([[0,0,1],[2/7,-3/7,6/7]])
P=np.array([[1,0,0],[3/np.sqrt(13),2/np.sqrt(13),0]])
def rhs(n,tan):
    return -np.exp(-1j*KA*n@D.T)[:,None,:]*(tan@P.T)
def rel(a,b):
    return (norm((a-b).reshape(-1,2),axis=0)/norm(b.reshape(-1,2),axis=0)).tolist()

def dyadic(mesh,coeff,xyz,order=8):
    """Independent strong current form. Tensor Gauss per triangle; both RHS together."""
    x,w=np.polynomial.legendre.leggauss(order)
    x,w=(x+1)/2,w/2
    v=mesh.vertices[mesh.faces]
    signed=np.vstack((np.zeros((1,2)),coeff))[abs(mesh.dof)]*np.sign(mesh.dof)[:,:,None]
    e=np.zeros((len(xyz),3,2),complex)
    for u,du in zip(x,w):
        for t,dt in zip(x,w):
            r=(1-u)*v[:,0]+u*((1-t)*v[:,1]+t*v[:,2])
            J=np.einsum('fid,fij->fdj',r[:,None,:]-v,signed)
            dr=xyz[:,None,:]-r
            R=norm(dr,axis=2)
            d=dr/R[:,:,None]
            q=1/(K*R)
            g=np.exp(-1j*K*R)/(4*np.pi*R)
            iso=g*(1-1j*q-q*q)
            axial=g*(-1+3j*q+3*q*q)
            dot=np.einsum('mfd,fdj->mfj',d,J)
            e+=(-1j*K*ETA*u*du*dt)*(np.einsum('mf,fdj->mdj',iso,J)
                    +np.einsum('mf,mfd,mfj->mdj',axial,d,dot))
    return e

def run(ratio,level,n,cutoff):
    t0,c0=time.perf_counter(),time.process_time()
    m=sphere(level,RADIUS*ratio)
    nrm,tan,w=points(n)
    a=((tan@rwg.field(m,K,nrm*RADIUS))*w[:,None,None]).reshape(-1,len(m.edges))
    b=(rhs(nrm,tan)*w[:,None,None]).reshape(-1,2)
    I,_,rank,s=la.lstsq(a,b,cond=cutoff)
    fit=rel(a@I,b)
    del a,b
    nh,th=elsewhere(549)
    trace=rel(th@(rwg.field(m,K,nh*RADIUS)@I),rhs(nh,th))
    nq,tq=elsewhere(37)
    E=dyadic(m,I,nq*RADIUS)
    strong=rel(tq@E,rhs(nq,tq))
    theta=np.linspace(0,np.pi,181)
    sn,cs=np.sin(theta)[:,None],np.cos(theta)[:,None]
    ff=[]
    for i,(d,p) in enumerate(zip(D,P)):
        h=np.cross(d,p)
        e=far(m,I[:,i],sn*p+cs*d)
        f=far(m,I[:,i],sn*h+cs*d)
        ff.append(np.stack(((e*(cs*p-sn*d)).sum(1),f@p)))
    ff=np.stack(ff)
    reference=mie(theta)[0]
    err=[float(norm(z-reference)/norm(reference)) for z in ff]
    np.savez_compressed(DATA/f'pec_aux_{level}_{round(100*ratio)}.npz',
          ratio=ratio,vertices=m.vertices,faces=m.faces,coeff=I,direction=D,polarization=P,
          singular=s,theta=theta,far=ff,mie=reference,check_points=nq*RADIUS,check_E=E)
    summary=dict(ratio=ratio,level=level,unknowns=len(I),NT=2*n*n,cutoff=cutoff,rank=int(rank),
              cond=float(s[0]/s[rank-1]),current_norm=norm(I,axis=0).tolist(),fit=fit,
              trace=trace,independent=strong,far=err,seconds=time.perf_counter()-t0,
              cpu=time.process_time()-c0,peak_MiB=rss())
    print(json.dumps(summary),flush=True)
    return summary

if __name__=='__main__':
    rows=[run(r,2,28,1e-11) for r in [.16,.21,.31,.42]]
    rows.extend(run(r,3,34,3e-14) for r in [.31,.42,.52])
    (DATA/'pec_auxiliary.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert max(v for q in rows[-3:] for v in q['far'])<1e-12
