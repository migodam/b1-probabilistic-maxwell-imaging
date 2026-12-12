"""Calibration and material updates in a controlled two-region Maxwell experiment."""
from common import *
sys.path.insert(0,str(D/'calibration'))
import geometry as geom
from physics import Fixture
from time import perf_counter,process_time
from itertools import product
from numpy.linalg import inv,norm
from score import write_csv
from scipy.linalg import lstsq

I=np.eye(4)
N0=np.block([[-I,I],[I,I]]).astype(complex)
Y=np.stack([I,2*I,3*I,I+np.diag([.25,.75,1.5,2.5]),2.5*I-.5*np.roll(I,1,axis=0)-.5*np.roll(I,-1,axis=0)])
NOISE=.0002
MODE=os.environ.get('P3_JOINT','short')
A=O/'joint'
RUN=A/MODE if MODE!='short' else A
MAXITER={'short':16,'long':256,'schur':32}[MODE]
CASES_J=list(product(range(2),(6,12),(0,1)))
ARMS={'fixed':None,'anchored':1.,'weak':.01}
def blocks(t,n):
    b=np.zeros((6,6,6,2))
    if t==0:
        b[1:3,2:4,2:4,0]=1
        b[3:5,3:5,1:3,1]=1
    else:
        b[1:5,2:3,2:4,0]=1
        b[2:4,3:5,3:5,1]=1
    for i in range(3):b=b.repeat(n//6,axis=i)
    return b.reshape(-1,2)
def upper(s):
    return s[:,*np.triu_indices(4)].ravel()
def noisy(w,rng):
    z=np.triu(rng.normal(size=w.shape)+1j*rng.normal(size=w.shape))
    return w+NOISE*(z+geom.T(np.triu(z,1)))
def gamma():
    return load(H/'legal'/'design.npz')['gamma'][1]
def acquire():
    G=gamma()
    for t,n in product(range(2),(6,12)):
        x=np.array([[1.25,2.1],[1.7,.95]])[t]
        b=blocks(t,n)
        model=Fixture(n,3.,fine=n==12)
        s,_,_,res=model.evaluate(b@x)
        assert res<1.e-5
        w=geom.sym(c.coded(s,G))
        for d in [0,1]:
            rng=np.random.default_rng(3121200+t)
            ws=noisy(geom.lft(N0,Y),rng)
            phase=np.diag(np.exp(.025j*d*np.array([1.,-.7,.6,-1.])))
            target=phase@w@phase
            data=noisy(target,rng)
            key=f'J{t}_n{n}_d{d}'
            c.write_npz(A/'legal'/f'{key}.npz',ws=ws,train=data[:18],basis=blocks(t,6),gamma=G)
            c.write_npz(A/'vault'/f'{key}.npz',x=x,res=res,test=data[18:],clean=target,
                        phase=phase,material=b@x)
def chart_step(N,y,w,wt):
    tangent=geom.Tangent(N,y,'sp')
    r=upper(geom.lft(N,y)-w)*wt
    vec=lstsq(tangent.dense()*wt[:,None],-r,lapack_driver='gelsy')[0]
    h=tangent.unpack(vec)
    for k in range(8):
        M=geom.update(N,h*.5**k,'sp')
        if norm(upper(geom.lft(M,y)-w)*wt)<norm(r):return M
    return N

def solve(data,arm):
    start,cpu=perf_counter(),process_time()
    model=Fixture(6,3.)
    b=data['basis'];G=data['gamma']
    N=N0.copy()
    for _ in range(10):
        M=chart_step(N,Y,data['ws'],np.ones(50))
        if norm(M-N)<1e-10:break
        N=M
    bg=N.copy()
    x=np.full(2,.6)
    weight=ARMS[arm]
    p=np.sqrt(1. if weight is None else weight)
    weights=np.repeat(np.r_[np.full(5,p),np.ones(18)],10)
    meas=np.concatenate([data['ws'],data['train']])
    state=0.
    def forward(x):
        nonlocal state
        s,ds,_,a=model.evaluate(b@x,jac=True)
        assert a<1e-5
        state=max(state,a)
        w,j=c.coded(s,G,derivative=True)
        w=geom.sym(w)
        Q=inv(I+w)
        y=2*Q-I
        v=(j@(ds[c.UPPER]@b)).reshape(24,10,2)
        dw=np.zeros((2,24,4,4),complex)
        i,k=np.triu_indices(4)
        dw[:,:,i,k]=dw[:,:,k,i]=v.transpose(2,0,1)
        return y,-2*Q@dw@Q
    def cost(N,y):
        return norm(upper(geom.lft(N,np.concatenate([Y,y[:18]]))-meas)*weights)**2
    def material_jac(N,y,dy):
        _,_,C,D=geom.blocks(N)
        Q=inv(C@y[:18]+D)
        return np.array([upper(-2*geom.T(Q)@z[:18]@Q) for z in dy]).T
    y,dy=forward(x)
    trace=[cost(N,y)]
    stop='cap'
    for it in range(MAXITER):
        j=material_jac(N,y,dy)
        r=upper(geom.lft(N,y[:18])-data['train'])
        reduced=weight is not None and MODE=='schur'
        if reduced:
            ys=np.concatenate([Y,y[:18]])
            rr=upper(geom.lft(N,ys)-meas)*weights
            jj=np.vstack([np.zeros((50,2)),j])
            tangent=geom.Tangent(N,ys,'sp')
            K=tangent.dense()*weights[:,None]
            X=np.column_stack((rr,jj))
            coeff=lstsq(K,X,lapack_driver='gelsy')[0]
            orth=X-K@coeff
            r,j=orth[:,0],orth[:,1:]
        step=np.linalg.lstsq(c.real_rows(j),-c.real_rows(r),rcond=None)[0]
        for i in range(8):
            trial=np.clip(x+.5**i*step,0,4)
            y1,dy1=forward(trial)
            Nt=N
            if reduced:
                h=-.5**i*coeff[:,0]-coeff[:,1:]@(trial-x)
                Nt=geom.update(N,tangent.unpack(h),'sp')
            if cost(Nt,y1)<trace[-1]:
                N,x,y,dy=Nt,trial,y1,dy1
                break
        if weight is not None and not reduced:
            N=chart_step(N,np.concatenate([Y,y[:18]]),meas,weights)
        trace.append(cost(N,y))
        if trace[-2]-trace[-1]<=1e-7*trace[-2]:
            stop='relative_objective' if trace[-2]>trace[-1] else 'no_decrease';break
    pred=geom.lft(N,y)
    # Schur information in the two real material directions at the final state
    j=material_jac(N,y,dy)
    K=geom.Tangent(N,np.concatenate([Y,y[:18]]),'sp').dense()*weights[:,None]
    L=np.vstack((np.zeros((50,2)),j))
    projected=L-K@lstsq(K,L,lapack_driver='gelsy')[0]
    from scipy.linalg import eigvalsh
    Gfixed=(L.conj().T@L).real
    Gjoint=(projected.conj().T@projected).real
    info=eigvalsh(Gjoint,Gfixed)
    assert np.max(np.diff(trace))<=1.e-12 and np.all(info>0)
    return dict(x=x,N=N,Nbg=bg,trace=trace,stop=stop,info=info,state=state,
        prediction=pred,cal=geom.lft(N,Y),jacobian=j,chart_jacobian=K,
        seconds=perf_counter()-start,cpu=process_time()-cpu,
        calls=model.ledger['evaluate_calls'],mvp=model.ledger['green_apply_rhs'])

def run():
    saved=[]
    for i,(t,n,d) in enumerate(CASES_J):
        key=f'J{t}_n{n}_d{d}'
        data=load(A/'legal'/f'{key}.npz')
        for arm in np.roll(list(ARMS),i%3):
            path=RUN/'predictions'/f'{key}_{arm}.npz'
            if not path.exists():c.write_npz(path,**solve(data,arm))
            z=load(path)
            assert np.isfinite(z['prediction']).all() and z['state']<1.e-5
            assert norm(z['N'].T@geom.J(4)@z['N']+2*geom.J(4))<1e-8
            saved.append(path.name)
            print(path.name,z['seconds'],z['stop'],flush=True)
    c.write_json(RUN/'sealed.json',saved)

def evaluate():
    sealed=json.loads((RUN/'sealed.json').read_text())
    assert len(set(sealed))==len(CASES_J)*len(ARMS)
    rows=[]
    for t,n,d in CASES_J:
        key=f'J{t}_n{n}_d{d}'
        data=load(A/'legal'/f'{key}.npz')
        ref=load(A/'vault'/f'{key}.npz')
        def sigma(x): return norm(upper(x))/np.sqrt(2*upper(x).size)/NOISE
        for arm in ARMS:
            f=f'{key}_{arm}.npz'
            assert f in sealed
            z=load(RUN/'predictions'/f)
            err=blocks(t,n)@z['x']-ref['material']
            rows.append(dict(id=key,arm=arm,grid=n,drift=d,material=norm(err)/norm(ref['material']),
                x1=z['x'][0],x2=z['x'][1],cal_sigma=sigma(z['cal']-data['ws']),
                train_sigma=sigma(z['prediction'][:18]-data['train']),
                held_sigma=sigma(z['prediction'][18:]-ref['test']),
                held_clean_sigma=sigma(z['prediction'][18:]-ref['clean'][18:]),
                fraction_at_weight1_if_fixed=z['info'][0],max_info=z['info'][1],
                steps=len(z['trace'])-1,stop=str(z['stop']),defect=z['state'].item(),
                seconds=z['seconds'].item(),cpu=z['cpu'].item(),mvp=z['mvp'].item()))
    E.mkdir(exist_ok=True,parents=True)
    write_csv(E/('joint.csv' if MODE=='short' else f'joint_{MODE}.csv'),rows)
if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument('action',choices=['acquire','run','evaluate'])
    globals()[args.parse_args().action]()
