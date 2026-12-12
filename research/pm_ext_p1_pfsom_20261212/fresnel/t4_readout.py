"""Separate matched-device test of all fixed 48³ TP readouts on a Colab GPU.
No target observations are used. The CPU snapshots remain the primary predictions.
"""
from contract import np, OUT, ONLINE, TARGETS, METHODS, Calibration, HI, wave_number, Kernel3
from fresnel_dbim import FresnelPorts
from batched_vie import bicgstab_rows
from time import perf_counter
from pathlib import Path
import json,zipfile,sys
import cupy as cp

def sync():
    cp.cuda.get_current_stream().synchronize()
    return perf_counter()

def table(f,geom,keys):
    kernel=Kernel3(geom.n,side=geom.width_m,k=wave_number(f))
    self_term=kernel.self_term
    st=cp.asarray(np.ascontiguousarray(kernel.hat.transpose(3,0,1,2)))
    pad=kernel.pad
    del kernel
    az,ri=np.unique(keys[:,3],return_inverse=True)
    dummy=np.tile(keys[:1],(len(az),1))
    dummy[:,3]=az
    rx=[]
    for i in range(0,len(az),6):
        ports=FresnelPorts(geom,dummy[i:i+6],cp,np.complex128)
        assert np.array_equal(ports.rx_keys,az[i:i+6])
        rx.append(ports.rx_incident.reshape(len(ports.rx_keys),-1))
        scale=ports.rx_scale
    rhs=cp.vstack(rx)
    cols,ti=np.unique(keys[:,1:3],axis=0,return_inverse=True)
    tx=cp.empty((2,len(cols),rhs.shape[1]),cp.complex128)
    for pol in (0,1):
        for i in range(0,len(cols),9):
            part=cols[i:i+9]
            a=np.tile(keys[:1],(len(part),1))
            a[:,1:3]=part
            a[:,4]=pol
            ports=FresnelPorts(geom,a,cp,np.complex128)
            assert np.array_equal(ports.tx_keys[:,:2],part)
            tx[pol,i:i+9]=ports.tx_incident.reshape(len(a),-1)
    return (st, self_term,pad,rhs,tx,scale,ri,ti)

def solve(x,cache,inst,pol):
    st,self_term,pad,rhs,tx,scale,ri,ti=cache
    n=len(x)
    hxx,hxy,hxz,hyy,hyz,hzz=st
    chi=cp.tile(cp.asarray(x,dtype=cp.complex128).ravel(),3)
    inv=1/(1-chi*self_term)
    calls=0
    def green(a):
        nonlocal calls
        calls+=len(a)
        y=cp.fft.fftn(a.reshape(-1,3,n,n,n),s=(pad,)*3,axes=(-3,-2,-1))
        gx,gy,gz=y[:,0],y[:,1],y[:,2]
        u=cp.empty_like(y)
        u[:,0]=gx*hxx+gy*hxy+gz*hxz
        u[:,1]=gx*hxy+gy*hyy+gz*hyz
        u[:,2]=gx*hxz+gy*hyz+gz*hzz
        return cp.fft.ifftn(u,axes=(-3,-2,-1))[:,:,:n,:n,:n].reshape(len(a),-1)
    def apply(z):
        j=z*inv
        return j-chi*green(j)
    j=cp.empty_like(rhs)
    errors=[]
    for i in range(0,len(rhs),6):
        b=rhs[i:i+6]*chi
        # Batched recurrences end in independent unshifted FP64 tests.
        z=bicgstab_rows(cp,apply,b,rtol=2.e-8,max_steps=80)
        a=inv*z
        r=a-chi*(rhs[i:i+6]+green(a))
        err=cp.linalg.norm(r,axis=1)/cp.maximum(cp.linalg.norm(b,axis=1),1.e-30)
        errors.extend(cp.asnumpy(err).tolist())
        j[i:i+6]=a
    assert len(errors)==36 and np.isfinite(errors).all() and max(errors)<=1.e-5
    rect=cp.asnumpy((j@tx.reshape(-1,j.shape[1]).T)*scale).reshape(len(j),2,-1)
    return inst.map_wave(rect[ri,1,ti],pol,rect[ri,0,ti]),errors,calls

def run(destination):
    cal=Calibration.load(ONLINE/'calibration.json')
    g=cal.geometry(48,.16)
    out=OUT/'t4'
    out.mkdir(parents=True,exist_ok=True)
    keys=[]
    for case in TARGETS:
        with np.load(ONLINE/(case+'_predict_keys.npz')) as data:
            kk=data['keys']
            keys.append(kk[(kk[:,4]==1)&np.isin(kk[:,0],HI)])
    device=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(device,bytes):
        device=device.decode()
    print('GPU',device,'CuPy',cp.__version__,flush=True)
    t0=sync()
    for f in HI:
        memo,keyref,setup=None,None,None
        for case,k in zip(TARGETS,keys):
            rows=k[k[:,0]==f]
            for method in METHODS:
                path=out/f'{case}_{method}_{f}.npz'
                if path.exists():continue
                if not np.array_equal(rows,keyref):
                    st=sync()
                    memo=table(f,g,rows)
                    setup=sync()-st
                    keyref=rows.copy()
                with np.load(OUT/'main'/case/method/'training.npz') as a:
                    x=a['material'][0].astype(float)
                for ax in range(3):x=x.repeat(2,axis=ax)
                st=sync()
                wave,rho,calls=solve(x,memo,cal.by_frequency[f],rows[:,4])
                wall=sync()-st
                assert np.isfinite(wave).all() and wave.shape==(len(rows),)
                record=dict(device=device,cupy=cp.__version__,case=case,method=method,MHz=f,
                            state_max=max(rho),shared_setup_elapsed=setup,wall=wall,green_columns=calls,
                            cuda_pool_bytes=cp.get_default_memory_pool().total_bytes())
                with path.with_suffix('.tmp').open('wb') as h:
                    np.savez(h,keys=rows,waveform=wave,rho=np.array(rho),info=json.dumps(record))
                path.with_suffix('.tmp').replace(path)
                print('GPU',case,method,f,'s',round(wall,3),'rho',max(rho),flush=True)
                setup=0.
        del memo
        cp.get_default_memory_pool().free_all_blocks()
    paths=sorted(out.glob('target-*.npz'))
    assert len(paths)==18
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in paths:z.write(p,p.name)
    print('GPU finish',round(sync()-t0,3),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
