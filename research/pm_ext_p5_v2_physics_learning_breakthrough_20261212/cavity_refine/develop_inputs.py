"""Four independent analytic random fields. This program requires no test measurement or label file."""
from common import *
from design import noise,wave_noise,HOLDOUT_SIGMA
from scipy.special import expit

def specimen(k,offset=0):
    rng=np.random.default_rng(806052+k+offset)
    y=(np.arange(36)+.5)/36-.5
    r=np.stack(np.meshgrid(y,y,y,indexing='ij'),axis=-1)
    waves=rng.normal(size=(18,3));waves*=rng.uniform(1.,5.,(18,1))/np.linalg.norm(waves,axis=1,keepdims=True)
    phase=rng.uniform(0,2*np.pi,18)
    p=np.cos(2*np.pi*(r@waves.T)+phase).sum(-1)/np.sqrt(9.)
    center=rng.uniform(-.09,.09,3)
    norm=np.sum(((r-center)/rng.uniform(.23,.37,3))**2,axis=-1)
    v=1.-norm+(.24+.06*k)*p
    vals=np.clip((v+(.03,.3,.045,.12)[k])/(.06,.6,.09,.24)[k],0.,1.)
    x=vals*(1.15+.47*k+.38*np.tanh(p))
    return x.reshape(12,3,12,3,12,3).mean((1,3,5))

def create():
    out=OUT/'independent'
    out.mkdir(exist_ok=True)
    c=contract()['conditions'][KEY]
    tic=clock()
    models=[model(12,h) for h in ('fit','h1','h2')]
    print('development model setup',clock()-tic,flush=True)
    rows=[]
    for k in range(4):
        seed=806052+k
        rng=np.random.default_rng(seed+1900)
        x=specimen(k)
        code=rng.integers(0,3,(20,8))
        new=rng.integers(0,3,(8,8))
        tolerance=1+.01*rng.normal(size=(8,3,3))
        gamma=loads(code,loss=2.,ron=2.)
        actual=loads(code,loss=2.,ron=2.,tolerance=tolerance)
        g2=loads(new,frequency=H2_FREQUENCY)
        f,a,b=[state(m,x,jac=False) for m in models]
        y=load(f[0],ACTIVE[4],actual)[0]+c['thermal_sigma']*wave_noise(rng,20,4)
        h1=a[0][np.ix_([12,13],ACTIVE[4])]+HOLDOUT_SIGMA*noise(rng,(2,4))
        h2=load(b[0],ACTIVE[4],g2)[0]+HOLDOUT_SIGMA*wave_noise(rng,8,4)
        key=f'dev_{k:02}'
        save_npz(out/(key+'.npz'),dict(x=x,y=y,gamma=gamma,h1=h1,h2=h2,g2=g2,code=code,new=new,tolerance=tolerance))
        row=dict(case=key,seed=seed,support=int(np.count_nonzero(x)),peak=float(x.max()),
                 max_state=max(z[2]['pde'] for z in (f,a,b)),at_s=clock()-tic)
        print(row,flush=True);rows.append(row)
    save_csv(HERE/'development_inputs.csv',rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):create()
