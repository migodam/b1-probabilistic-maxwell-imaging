"""Six prospective independent 12/24 samples. Separate collect and estimate invocations."""
import sys
from engine import scan,public
import image_run
from image_run import *
from refine import run_pass
from contract import acquisition_times
J=OUT/'fresh'
def sensor(r,x,symmetric=True):
    if symmetric:
        i,j=np.triu_indices(x.shape[-1])
        z=sensor(r,x[...,i,j],False)
        u=np.empty_like(x)
        u[...,i,j]=z;u[...,j,i]=z
        return u
    return r.standard_normal(x.shape)+1j*r.standard_normal(x.shape)
def acquire(i):
    from a_prior import draw
    target=f'u{i}'
    truth=J/'vault'/(target+'.npz')
    inputs=[J/'packets'/(target+'_'+v+'.npz') for v in ('ideal','coded')]
    if truth.exists() and all(f.exists() for f in inputs):
        for f in [truth,*inputs]:print('SAVED',f.relative_to(OUT),flush=True)
        return
    des=public(OUT/'legal/design12.npz')
    rng=np.random.default_rng(56120261212+i)
    tolerance=rng.uniform(.995,1.005,(12,3,3))
    g=np.stack([load_states(des['codes'],f,tolerance) for f in FREQUENCIES])
    coarse,x=draw(i,12);x=x.reshape((24,)*3)
    fs=models(24,True);clear(fs);start=ledger(fs);tic=time.perf_counter()
    sols=[f.solve(x) for f in fs]
    c=ledger(fs)-start;c[3]=max(sol[2] for sol in sols)
    S=np.stack([s[0] for s in sols]);a,b=waves(S,g)
    a0,b0=waves(np.stack([f.f.background_S[:,:16] for f in fs]),g)
    p=dict(x_fine=x,x_projected=coarse.reshape((12,)*3),tolerance=tolerance,fine_s=S,device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,
           h1_blank=a0,h2_blank=b0,h1_clean=a,h2_clean=b,cost=c,wall=time.perf_counter()-tic)
    clock=acquisition_times(70)
    for v,f in zip(('ideal','coded'),inputs):
        w=training(S[:4],g,v);sig=clock[v]['thermal_sigma']
        save(f,y=w+sig*sensor(rng,w),sigma=sig)
    for h,z in [('h1',a),('h2',b)]:
        sig=clock['coded']['thermal_sigma']
        p[h+'_70']=z+sig*sensor(rng,z,h=='h2')
        p[h+'_sigma_70']=sig
    save(truth,**p)
def fit(i):
    d=public(OUT/'legal/design12.npz')
    image_run.OUT=J
    write_npz(J/'legal/design12.npz',**d)
    for v in ('ideal','coded'):
        key=f'u{i}_{v}'
        p=public(J/'packets'/(key+'.npz'))
        y=p['y'];sig=float(p['sigma'])
        method='base';nom=d['gamma'];g=nom[:4];wt=None
        if v=='coded':
            f=J/'decisions'/(key+'.npz')
            if f.exists():print('SAVED',f.relative_to(OUT),flush=True)
            else:save(f,**scan(y,sig,d))
            h=public(f)
            if np.any(h['decision']):method='auto';g=h['gamma'];wt=np.ones((4,24))
        write_npz(J/'legal'/(key+'.npz'),**p,**(dict(gamma=g,weights=wt) if method=='auto' else {}))
        image_run.fit_one(key,12,v,method,['mid'])
        z=public(J/'image'/f'{key}_{method}_mid.npz')
        for m in ['repeat','adapt']:
            f=J/'image'/f'{key}_{method}_{m}.npz'
            if f.exists():print('SAVED',f.relative_to(OUT),flush=True)
            else:save(f,**run_pass(J,z,12,v,y,g,nom,sig,m,wt))
if __name__=='__main__':
    hardware()
    for i in range(200,206):{'acquire':acquire,'fit':fit}[sys.argv[1]](i)

