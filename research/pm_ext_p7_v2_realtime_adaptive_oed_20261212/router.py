"""A constructive reciprocal passive countermodel. No antenna VIE is used here."""
from study import *
from time import perf_counter_ns,perf_counter
from scipy.linalg import hadamard
import math
OUT=U/'router'
A=.52
B=.24
R=.12
G=10**(-.1)
H=hadamard(16).astype(float)
L=15
SIG=A*A*G*G*R
N=64
SEED=71212284
RHO=(2,4,8,12,20,40)
MODES=('random','empty','network','serial','pipe')
def design():
    i=np.arange(16)
    a=i//4;b=i%4
    rows=np.stack([H[4*j]*np.where(b==3,-1,1) for j in range(4)])
    cols=np.stack([H[j]*np.where(a==3,-1,1) for j in range(4)])
    candidates=list(rows)+list(cols)
    focus=[]
    for j in range(1,16):
        mask=H[j]
        first=len(candidates)
        candidates.extend([mask,-mask])
        for k in range(16):
            v=mask.copy();v[(k+3*j)%16]=0
            candidates.extend([v,-v])
        focus.append(np.arange(first,first+16))
    rng=np.random.default_rng(SEED+1)
    while len(candidates)<544:candidates.append(rng.integers(-1,2,16))
    g=np.array(candidates,dtype=np.int8)
    assert len(np.unique(g,axis=0))==544
    mu=g.mean(1)*G
    c=(G*g@H[1:].T/16)**2
    assert np.array_equal(c[:8]>1e-12,np.r_[np.eye(4,dtype=bool)[:,a[1:]],np.eye(4,dtype=bool)[:,b[1:]]])
    return g,mu,c,np.array(focus)
def verify_network(g,mu,c):
    from numpy.linalg import svd,solve
    m=np.zeros((18,18),complex)
    m[0,1:17]=m[1:17,0]=A/4
    m[1,-1]=m[-1,1]=B
    err=[];sv=[]
    for j in range(1,16):
        x=R*np.exp(1j*.193*j)
        m[1:17,1:17]=x*np.outer(H[j],H[j])/16
        assert np.allclose(m,m.T)
        sv.append(svd(m,compute_uv=False)[0])
        load=G*g
        v=solve(np.eye(16)-m[1:17,1:17]*load[:,None,:],np.broadcast_to(m[1:17,0],(544,16))[...,None])[...,0]
        w=(v*load)@m[[0,17],1:17].T
        target=A**2*(mu+c[:,j-1]*x/(1-mu*x))
        hidden=A*B*load[:,0]/4*(1+(load@H[j])/16*x/(1-mu*x))
        err.append(max(abs(w[:,0]-target).max(),abs(w[:,1]-hidden).max()))
    assert max(sv)<1 and max(err)<1.e-14
    return dict(max_sv=float(max(sv)),direct_checks=544*15,max_wave_delta=float(max(err)))
def choose_static(mat,sg,method,prior):
    # A real derivative acts independently on each quadrature at the empty network.
    v=(prior/sg)**2*np.eye(mat.shape[1]);seen=[];traces=[]
    for _ in range(24):
        tmp=mat@v
        h=1+np.einsum('ij,ij->i',mat,tmp)
        gain=np.log(h) if method=='D' else np.einsum('ij,ij->i',tmp,tmp)/h
        gain[seen]=-np.inf
        j=int(np.argmax(gain))
        seen.append(j)
        v-=np.outer(tmp[j],tmp[j])/h[j]
        v=.5*(v+v.T)
        traces.append(np.trace(v))
    return np.array(seen)
def books(g,c,sg):
    rng=np.random.default_rng(SEED+2)
    t=np.c_[np.ones(544),A*G*g/4]
    u,v=np.triu_indices(17)
    network=t[:,u]*t[:,v]*(1+(u!=v))
    return dict(random=rng.permutation(544)[:24],empty=choose_static(A*A*c,sg,'D',.10),
                network=choose_static(network,sg,'A',.06))
def switch(y,packets):
    # Legs are noninteracting with any held waves. Only use completed row and column probes.
    tic=perf_counter_ns()
    z=np.abs(y)
    chosen=int(np.argmax((z[:4,None]+z[None,4:]).ravel()[1:]))
    packet=packets[chosen].tobytes()
    w=(perf_counter_ns()-tic)*1.e-9
    return chosen,packet,w

def estimate(y,c,mu,sd):
    # All 15 alternatives are fit without a position or amplitude label.
    a=A*A*c
    x=np.zeros((len(y),15),complex)
    inversesd=1/sd**2
    scores=[]
    for _ in range(5):
        denom=1/(1-mu[:,:,None]*x[:,None,:])
        jac=a*denom**2
        res=y[:,:,None]-a*x[:,None,:]*denom
        step=(res*jac.conj()*inversesd[:,:,None]).sum(1)/np.maximum(1.e-30,(abs(jac)**2*inversesd[:,:,None]).sum(1))
        x+=step
        x=x/np.maximum(1.,abs(x)/.20)
    residual=y[:,:,None]-a*x[:,None,:]/(1-mu[:,:,None]*x[:,None,:])
    winner=((abs(residual)/sd[:,:,None])**2).sum(1).argmin(1)
    return winner,x[np.arange(len(x)),winner]
def complex_noise(rng,shape):
    return rng.normal(size=shape)+1j*rng.normal(size=shape)
def simulate(g,mu,c,focus):
    rng=np.random.default_rng(SEED)
    t=np.repeat(np.arange(L),N)
    idx=np.arange(len(t))
    phi=rng.uniform(-1.2,1.2,len(t))
    x=R*np.exp(1j*phi)
    one=np.eye(L)
    hs=A*B*G**2/4
    h1=hs*one[t]*x[:,None]
    h2=A*A*G**2*one[t]*(R*np.exp(1.2j*phi[:,None]))
    noise=complex_noise(rng,(len(x),24))
    n1,n2=[complex_noise(rng,h1.shape) for _ in range(2)]
    summary=[];breakdown=[];static_codes=[];runs=[]
    reorder=np.arange(8)
    for rho in RHO:
        sg=SIG/rho
        static=books(g,c,sg)
        for b,seq in static.items():
            for ll,z in enumerate(seq):
                static_codes.append(dict(rho=rho,arm=b,slot=ll+1,code=z))
        # Four additional distinct probes in flight, chosen before localization.
        pending=np.array([i for i in static['empty'] if i>=8][:4])
        for k in KS:
            for arm in MODES:
                seq=np.empty((len(t),k),int)
                wall=np.zeros(len(t));sd=np.full((len(t),k),sg)
                pilot=-np.ones(len(t),int)
                if arm in static:
                    seq[:]=static[arm][:k]
                else:
                    lag=4 if arm=='pipe' else 0
                    n=min(k,8+lag)
                    warm=np.r_[reorder,pending][:n]
                    seq[:,:n]=warm
                    if k>n:
                        # Fill the tail from the larger focused book, excluding pending codes.
                        tails=np.array([[q for q in range(f[0],f[0]+34) if q not in warm][:k-n] for f in focus])
                        packets=np.ascontiguousarray((1+g[tails]).astype('uint8'))
                        p=A*A*c[:8,t].T*x[:,None]/(1-mu[:8]*x[:,None])+sg*noise[:,:8]
                        for l,w in enumerate(p):
                            j,cmd,wall[l]=switch(w,packets)
                            seq[l,n:]=tails[j]
                            pilot[l]=j
                            assert cmd==packets[j].tobytes()
                        stall=np.maximum(wall-.112*lag,0.)
                        assert np.all(stall<.1*(k-n))
                        sd[:,n:]*=np.sqrt(.1/(.1-stall[:,None]/(k-n)))
                assert not np.any(np.diff(np.sort(seq),axis=1)==0)
                ci=c[seq,t[:,None]]
                u=mu[seq]
                y=A*A*ci*x[:,None]/(1-u*x[:,None])+noise[:,:k]*sd
                # Information in units of one perfectly aimed slot.
                fi=(abs(ci/(1-u*x[:,None])**2/G**2)**2*(sg/sd)**2).sum(1)
                m,s=estimate(y,c[seq],u,sd)
                delta=np.angle(s/x)
                ok=m==t
                peak=np.abs(s)
                truth=one[t]*x[:,None]
                fitted=one[m]*s[:,None]
                r1=hs*fitted
                r2=A*A*G**2*one[m]*(peak*np.exp(1.2j*np.angle(s)))[:,None]
                err=np.linalg.norm(fitted-truth,axis=1)/R
                def rel(v,w):return np.linalg.norm(v-w)/np.linalg.norm(w)
                good=pilot>=0
                cap=k/L/(1-(G*R)**2)**2
                summary.append(dict(rho=rho,k=k,arm=arm,realizations=len(t),hit_pilot=float(np.mean(pilot==t)) if good.any() else '',
                    detected=float(ok.mean()),false_positive_rate=float((~ok).mean()/14),
                    core_ratio=float(np.mean(peak*ok)/R),field_rmse=float(np.sqrt(np.mean(err**2))),
                    phase_cond_rmse=float(np.sqrt(np.mean(delta[ok]**2))) if ok.any() else '',
                    h1_clean=rel(r1,h1),h2_clean=rel(r2,h2),h1_noisy=rel(r1,h1+sg*n1),h2_noisy=rel(r2,h2+sg*n2),
                    mean_fi=float(fi.mean()),harmonic_fi=float(1/np.mean(1/fi)) if fi.min()>1.e-28 else 0,
                    static_mean_bound=cap,ratio_to_bound=np.sqrt(fi.mean()/cap),
                    decision_ms_median=1000*np.median(wall),decision_ms_max=1000*wall.max(),
                    loss_ms=1000*np.mean(np.maximum(0.,wall-(.448 if arm=='pipe' else 0.)))))
                if arm in static:assert fi.mean()<cap+1.e-9
                for j in range(15):
                    ix=t==j
                    breakdown.append(dict(rho=rho,k=k,arm=arm,mode=j+1,hit=ok[ix].mean(),mean_fi=fi[ix].mean(),
                        mean_snr=np.sqrt(fi[ix]).mean(),rmse=np.sqrt(np.mean(err[ix]**2))))
                runs.append(np.stack([t,phi,pilot,m,s.real,s.imag,fi,wall],axis=1))
    for row in summary:
        for b in ('empty','network'):
            base=next(z for z in summary if z['arm']==b and row['rho']==z['rho'] and row['k']==z['k'])
            row['snr_vs_'+b]=math.sqrt(row['mean_fi']/base['mean_fi'])
    save_csv(OUT/'summary.csv',summary);save_csv(OUT/'modes.csv',breakdown)
    save_csv(OUT/'static.csv',static_codes)
    write_npz(OUT/'realizations.npz',records=runs,pool=g,focus=focus)
    return summary
def main():
    OUT.mkdir(exist_ok=True)
    tic=perf_counter()
    g,mu,c,f=design()
    stats=verify_network(g,mu,c)
    summary=simulate(g,mu,c,f)
    stats.update(wall_s=perf_counter()-tic)
    write_json(OUT/'check.json',stats)
    print(stats)
    for z in summary:
        if z['k']==24 and z['arm']=='serial':
            print(z['rho'],*(round(z[i],4) for i in ('hit_pilot','detected','mean_fi','ratio_to_bound','snr_vs_empty','field_rmse')))
if __name__=='__main__':main()
