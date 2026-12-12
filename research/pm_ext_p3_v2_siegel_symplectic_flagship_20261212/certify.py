"""Six independent held-material folds on exposed P3 observations. Never mix certificate families."""
from base import *
import contract as c, stages
from intrinsic import waves
from scipy.linalg import eigvalsh, solve
from itertools import product
out=O/'cert'
a=c.ACTIVE
n=16
b=np.setdiff1d(np.arange(n),a)
Z,i,j,prod=stages._sign_candidates(n,tuple(a))
assert np.all(Z[0]==1)
K=(1.-prod[1:])/2
G=(np.eye(n)[i]-np.eye(n)[j])[:,b].T.copy()
u,v=np.triu_indices(n);off=u!=v
def L(w):return (G*w)@G.T
def margins(s,p,jac,sigma,bg):
    sh=s[i,j];ph=p[i,j]
    C=np.real(sh.conj()*ph)
    w=abs(sh)**2
    A=K@w
    W=L(w)
    m=K@C
    # The posterior local shape is not taken to be a calibrated Gaussian law.
    H=jac.conj().T@jac/(sigma**2)+np.eye(len(u))/.06**2
    cov=solve(H,np.eye(len(u)),assume_a='pos')+np.diag(abs((p-bg)[u,v])**2+.0025**2)
    U=K*sh.conj()
    T=np.sqrt(np.einsum('ij,ij->i',U@cov[off][:,off],U.conj()).real)
    scales=dict(ball=np.sqrt(A*.5),cut=A,product=K@(abs(sh)*abs(ph)),direction=T,ellipsoid=T)
    values={name:(m/scl).min() for name,scl in scales.items()}
    values.update(sdp=eigvalsh(L(C),W)[0])
    return values,dict(s=s,p=p,m=m,W=W,C=C,cov=cov,**scales)
def residual(f,t):
    s,p=f['s'],f['p']; e=(p-t)[u,v]; ce=np.real(np.conj(s[i,j])*e[off])
    proj=K@ce
    vals={k:np.max(proj/f[k]) for k in ['cut','product','direction']}
    vals.update(ball=norm(p-t),ellipsoid=np.sqrt(np.vdot(e,solve(f['cov'],e,assume_a='pos')).real),
                sdp=eigvalsh(L(ce),f['W'])[-1])
    mc=(f['m']-proj).min()
    lam=np.linalg.eigvalsh(L(f['C']-ce))[0]
    return vals,dict(min_true_cut=mc,min_true_dual=lam,correct=int(mc>0))
def samples(t):
    for db,method,k in product((65,70,80),('cayley','siegel'),[2,3]):
        yield dict(obj=t,db=db,method=method,band=k,id=f'{method}_{t}_{db}_{k}')
def features():
    des=load(H/'legal/design.npz')
    rows=[]
    for t in c.TARGETS:
        for row in samples(t):
            db,m,k=row['db'],row['method'],row['band']
            start=times()
            f=H/'stage1'/f'{t}_{db}_passive.npz' if m=='cayley' else P1/'network'/f'{t}_{db}.npz'
            raw=load(f)['scattering'][k]
            d=load(P1/'choice'/f'{m}_{t}_{db}.npz')[f'change_{k}']
            s=flip(raw,d)
            p=mirror(load(P1/('pilot' if m=='cayley' else 'pilot_siegel')/f'{t}_{db}.npz')['pred'][k-2])
            j0=waves(s,a,des['gamma'][k],True)[1]
            sig=float(load(H/'legal'/f'{t}.npz')[f'coded_sigma_{db}'])
            values,x=margins(s,p,j0,sig,des['background_s'][k])
            dt=elapsed(start)
            save(out/'features'/(row['id']+'.npz'),**x,**{'val_'+k:v for k,v in values.items()})
            rows.append(dict(**row,wall=dt[0],cpu=dt[1],**values))
    write(E/'cert_input.csv',rows)
def label(t):
    # Executed only on the five training objects of a fold, or after predictions.
    truth=load(H/'vault'/f'{t}.npz')['fine_s']
    rows=[]
    for r in samples(t):
        f=load(out/'features'/(r['id']+'.npz'))
        vals,test=residual(f,mirror(truth[r['band'],:n,:n]))
        rows.append(dict(**r,**vals,**test))
    return rows
families=['ball','cut','sdp','product','ellipsoid','direction']
def folds():
    rows=[]
    for t in c.TARGETS:
        train=[label(tt) for tt in c.TARGETS if tt!=t]
        limit={name:max(0,max(max(x[name] for x in group) for group in train)) for name in families}
        for r in samples(t):
            f=load(out/'features'/(r['id']+'.npz'))
            for k in families:
                m=float(f['val_'+k])
                rows.append(dict(**r,kind=k,score=m,tau=limit[k],issued=int(m>limit[k]+1e-10)))
    write(E/'cert_online.csv',rows)
def score():
    lab={r['id']:r for t in c.TARGETS for r in label(t)}
    rows=[]
    for r in read(E/'cert_online.csv'):
        z=lab[r['id']];k=r['kind']; eps=z[k]
        ok=z['correct'];unique=z['min_true_dual']>0
        rows.append(dict(**r,err=eps,covered=int(eps<=float(r['tau'])),oracle=int(eps<float(r['score'])),
                         correct=ok,unique=int(unique),false=int(int(r['issued']) and (not ok or (k=='sdp' and not unique)))))
    write(E/'cert.csv',rows)
    for k in families:
        print(k,[(x,sum(int(r[x]) for r in rows if r['kind']==k)) for x in ['issued','covered','oracle','correct','unique','false']])
if __name__=='__main__':
    for job in sys.argv[1:] or ['features','folds','score']:globals()[job]()
