"""Frozen-path nonlinear attribution of the two historical estimates. No test labels."""
from spectrum import *
def integrate(n,j,q):
    v=('ideal','coded')[j%2]
    key=f'n{n}_{j//2}_{v}'
    path=OUT/'paths'/f'{key}_{q}.npz'
    if path.exists():print('SAVED',path.relative_to(OUT),flush=True);return
    fs=models(n,False);clear(fs)
    with np.load(OUT/'legal'/(key+'.npz')) as z:x=z['x'];delta=z['BAE']-x
    with np.load(OUT/'legal'/f'design{n}.npz') as z:g=z['gamma']
    with np.load(OUT/'spectra'/(key+'.npz')) as z:parts=z['parts']
    np.testing.assert_allclose(parts.sum(1),delta.ravel(),atol=1.e-10)
    t0=time.perf_counter();cpu=time.process_time();t,w=np.polynomial.legendre.leggauss(q)
    a=[];b=[];defects=[];cost=ledger(fs)
    for f in (.5*(1+t)):
        partial=[]
        for i,solver in enumerate(fs):
            s,ds,err,dh=solver.solve(x+f*delta,True,all_tangent=True)
            dp=extent(ary(ds).astype(complex)@parts)
            defects.append(err)
            if i<4:
                partial.append(probe(s,dh.astype(complex)@parts,dp,g[i]))
            else:
                E=load_transfer(s[:16],ACTIVE,g[4])
                b.append(np.einsum('cja,jkb,ckd->bcad',E,dp,E,optimize=True))
        a.append(np.stack(partial,axis=1))
    c=ledger(fs)-cost;c[3]=np.max(defects)
    p=dict(dh1=np.einsum('i,i...->...',w*.5,a),dh2=np.einsum('i,i...->...',w*.5,b),
        cost=c,wall=time.perf_counter()-t0,cpu=time.process_time()-cpu,peak=gpu_mem(),
        device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,q=q)
    print('path',key,q,round(p['wall'],3),c[3],flush=True);save(path,**p)
if __name__=='__main__':
    hardware()
    for spec in sys.argv[1:]:
        n,q,*which=map(int,spec.split(','))
        for j in which or range(12):integrate(n,j,q)
