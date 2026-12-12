"""Frozen six-step closed-PEC comparison. Fitting reads only the public packet."""
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter as clock, process_time as cpu, time as utc

for k in ('VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
Q='port_maxwell_highq_parasitic_20261209'
DATA=Path(os.environ.get('P5_CAVITY_INPUT',ROOT/'.artifacts'/Q/'closed_modal'))
OUT=Path(os.environ.get('P5_CAVITY_OUTPUT',ROOT/'.artifacts'/HERE.parent.name/'cavity'))
sys.path.insert(0,str(ROOT/'research'/Q))
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.sparse.linalg import aslinearoperator
from window import ACTIVE, make_model, read_json, write_json
from network import load, z_to_s, upper
from inverse import _Waves, _material_problem
from acquire import save_npz, rms
from score_window import save_csv
from design import H2_FREQUENCY, loads
sys.path.append(str(ROOT/"research"/"port_maxwell_highres_3d_benchmark_20261211"))
from material_polish import _lbfgsb_step
KEY='p4_k20_s75_r2_l1'
ARMS=('C','B')
IDS=[f'pmpc09_3d_{i+1:02}' for i in range(6)]
SCHEDULE=(24.,12.,8.,4.,2.,1.)

def denoise(z,n):
    v=z.reshape((n,)*3)
    out=v.copy()
    for a in range(3):
        u,w=np.moveaxis(v,a,0),np.moveaxis(out,a,0)
        delta=np.diff(u,axis=0)
        flux=(.35/6)*np.exp(-.5*(delta/.35)**2)*delta
        w[:-1]+=flux
        w[1:]-=flux
    return out.ravel()

def audit(model,x,jac=False):
    Z,dZ=model.forward(x,jac=jac,audit=True)
    err=float(model.last_audit['relative_state_residual'])
    if not np.isfinite(err) or err>1e-5:
        write_json(OUT/'failure.json',dict(at=utc(),phase='Maxwell state',error=str(err)))
        raise ArithmeticError(f'original relative state residual {err}')
    return Z,dZ,err

def fit_one(model,offset,data,gamma,sigma,arm,object_id):
    t0,p0=clock(),cpu()
    active=ACTIVE[4]
    x,lo,hi,center,R=_material_problem(model,.12,(0.,4.),.75,.55)
    waves=_Waves(data,sigma,len(active))
    history=[]; den_s=0.; trajectory=[x]
    for k in range(7):
        t=clock()
        Z,dZ,err=audit(model,x,jac=k<6)
        S,dS=z_to_s(Z+offset,dZ)
        y,dy=load(S,active,gamma,dS)
        r_data=waves.residual(y)
        r=np.concatenate((r_data,R@(x-center)))
        event=dict(object_id=object_id,arm=arm,step=k,state_res=err,
                   sse=float(r@r),fit_rms=rms(upper(y-data)),wave_s=clock()-t,
                   passive_sv=float(np.linalg.norm(S,ord=2)))
        history.append(event)
        if k==6:
            break
        # Same real-component normalization as P5, with 20 x 10 complex samples.
        t=clock()
        J=np.vstack((waves.jacobian(dy),R))
        m=r_data.size
        assert m==400
        op=aslinearoperator(J/np.sqrt(m))
        grad=op.rmatvec(r/np.sqrt(m))
        d,info=_lbfgsb_step(op,grad,x,np.maximum(x-.8,lo),np.minimum(x+.8,hi),SCHEDULE[k]/m,60)
        z=np.clip(x+.9*d,lo,hi)
        event.update(gn_s=clock()-t,mu=SCHEDULE[k],**info)
        if arm=='B':
            t=clock()
            x=denoise(z,model.n)
            den_s+=clock()-t
        else:
            x=z
        trajectory.append(x)
    elapsed,pelapsed=clock()-t0,cpu()-p0
    receipt=dict(object_id=object_id,arm=arm,fit_s=elapsed,fit_cpu_s=pelapsed,
                 denoise_s=den_s,fit_states=len(history),max_fit_res=max(i['state_res'] for i in history),
                 fit_rms=history[-1]['fit_rms'],fit_combined_sigma=sigma,fit_sse=history[-1]['sse'],
                 stop='six_steps_audited',acquisition_s=12.,training_s=0.,polish_s=0.)
    return np.array(trajectory),y,history,receipt

def fit():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'materials.json').exists():
        raise FileExistsError('Choose a fresh P5_CAVITY_OUTPUT for a rerun')
    start,p=clock(),cpu()
    g=read_json(DATA/'contract.json')
    assert g['geometry']=='closed_modal' and (g['coarse_n'],g['fine_n'])==(6,12)
    setting=g['conditions'][KEY]
    assert tuple(setting[k] for k in ('snr','na','k','ron','loss'))==(75,4,20,2.,1.)
    sigma=float(np.hypot(setting['thermal_sigma'],setting['model_sigma']))
    with np.load(DATA/'legal.npz',allow_pickle=False) as a:
        assert list(a['objects'])==g['observations']==IDS
        data=a[KEY+'_raw']
        gamma=a[KEY+'_gamma']
        offset=a['z_empty_fine']-a['z_empty_coarse']
        axes=a['axes']
    model=make_model(g['geometry'],geometry_config=g['geometry_config'])
    assert np.allclose(np.stack(model.axes),axes)
    setup_s,setup_cpu=clock()-start,cpu()-p
    history=[];receipts=[]
    states=np.empty((6,2,7,216))
    ys=np.empty((6,2,20,4,4),complex)
    for i,obj in enumerate(IDS):
        for j in ((0,1) if i%2==0 else (1,0)):
            result=fit_one(model,offset,data[i],gamma,sigma,ARMS[j],obj)
            states[i,j],ys[i,j],trace,rec=result
            history.extend(trace);receipts.append(rec)
            print(obj,ARMS[j],round(rec['fit_s'],3),rec['max_fit_res'],flush=True)
    assert np.isfinite(ys).all() and np.isfinite(states).all()
    save_npz(OUT/'materials.npz',dict(trajectory=states,fit=ys,ids=IDS,arms=ARMS,axes=axes))
    save_csv(HERE/'trajectory.csv',history)
    write_json(OUT/'materials.json',dict(complete=True,count=12,at_epoch_s=utc(),ids=IDS,
               arms=ARMS,observation_key=KEY,fit_setup_s=setup_s,fit_setup_cpu=setup_cpu,
               platform=platform.platform(),fit_batch_s=clock()-start,fit_batch_cpu_s=cpu()-p,rows=receipts))

def readout():
    # This process cannot change any fitted voxel. For this modal geometry the
    # empty feed impedance is identical on both grids; see geometry._modal_feed.
    receipt=read_json(OUT/'materials.json')
    assert receipt['complete'] and len(receipt['rows'])==12 and receipt['ids']==IDS
    if (OUT/'seal.json').exists():
        raise FileExistsError('Already sealed')
    start,p=clock(),cpu()
    with np.load(OUT/'materials.npz',allow_pickle=False) as a:
        x=a['trajectory'][:,:,-1,:].copy()
        assert list(a['ids'])==IDS and tuple(a['arms'])==ARMS and x.shape==(6,2,216)
    g=read_json(DATA/'contract.json')
    f1=make_model(g['geometry'],1.,holdout=True,geometry_config=g['geometry_config'])
    f2=make_model(g['geometry'],H2_FREQUENCY,geometry_config=g['geometry_config'])
    setup_s,setup_cpu=clock()-start,cpu()-p
    active=ACTIVE[4]
    s1=np.empty((6,2,14,14),complex)
    s2=np.empty((6,2,12,12),complex)
    info={}
    for i in range(6):
        for j in ((1,0) if i%2==0 else (0,1)):
            t,c=clock(),cpu()
            z1,_,e1=audit(f1,x[i,j])
            z2,_,e2=audit(f2,x[i,j])
            s1[i,j]=z_to_s(z1)[0]; s2[i,j]=z_to_s(z2)[0]
            info[i,j]=dict(readout_s=clock()-t,readout_cpu_s=cpu()-c,h1_state=e1,h2_state=e2)
    save_npz(OUT/'bare.npz',dict(s1=s1,s2=s2,x=x))
    # The original packet places the *design* alongside protected arrays.
    # After freezing both bare S matrices, only the nominal new codes are loaded.
    with np.load(DATA/'sealed.npz',allow_pickle=False) as src:
        code=src['h2_code']
    assert code.shape==(8,8) and np.isin(code,[0,1,2]).all()
    gamma=loads(code,frequency=H2_FREQUENCY)
    h1=s1[...,np.array([12,13])[:,None],active]
    h2=np.empty((6,2,8,4,4),complex)
    for row in receipt['rows']:
        i,j=IDS.index(row['object_id']),ARMS.index(row['arm'])
        t,c=clock(),cpu()
        h2[i,j]=load(s2[i,j],active,gamma)[0]
        row.update(info[i,j])
        row['readout_s']+=clock()-t
        row['readout_cpu_s']+=cpu()-c
    assert h1.shape==(6,2,2,4) and np.isfinite(h1).all() and np.isfinite(h2).all()
    save_npz(OUT/'predictions.npz',dict(x=x.reshape(6,2,6,6,6),h1=h1,h2=h2,ids=IDS,arms=ARMS,
             h2_code=code,gamma=gamma,z_h1_empty=f1._feed,z_h2_empty=f2._feed))
    receipt.update(prediction_seal=True,forecast_at_epoch_s=utc(),new_code_key='h2_code',
                   prediction_file='predictions.npz',readout_setup_s=setup_s,
                   readout_setup_cpu=setup_cpu,readout_batch_s=clock()-start,readout_batch_cpu_s=cpu()-p)
    write_json(OUT/'seal.json',receipt)

if __name__=='__main__':
    import argparse
    q=argparse.ArgumentParser()
    q.add_argument('step',choices=['fit','readout'])
    with threadpool_limits(limits=1):
        {'fit':fit,'readout':readout}[q.parse_args().step]()
