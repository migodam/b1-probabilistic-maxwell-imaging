"""Paired GPU replay. Both branches evaluate the same FFT-I currents' raw material snapshots.

Reproduce the historical five timestamps on three fit tones. No held keys are used.
"""
from campaign import *
from gpu_backend import FrequencyBackends

FREQ=(4000,6000,7250)
STEPS=(1,2,3,5,10)
def replay(t):
    path=OUT/'recycle'/t
    if (path/'control_seal.json').exists():checkseal(path/'control_seal.json');return
    path.mkdir(parents=True,exist_ok=True)
    src=OUT/t/'FFT-air'
    checkseal(src/'fit_seal.json')
    with np.load(src/'aux.npz') as z:xs=z['chi']
    cal=Calibration.load(DATA/'calibration.json')
    factory=FrequencyBackends(width=16,method='jacobi_recycle',warm_ports=True,residual_refinement=False)
    tic=clock()
    b=train(t,24,FREQ)
    tasks=[]
    for e in b:
        geom=cal.geometry(24,SIDE)
        ports=FresnelPorts(geom,e.k,cp,np.complex128)
        assert norm(rows(ports.rx_incident)-e.H)==0
        assert norm(rows(ports.tx_incident)-e.tx)==0
        tasks.append((e,ports,factory(e.f,geom)))
    sync()
    setup=clock()-tic
    records=[];archive={}
    for step in STEPS:
        x=cp.asarray(xs[step-1].ravel())
        idx=active(x)
        for e,ports,solver in tasks:
            def current():
                obj=e.audit(x,idx,force_fft=True)
                return host(obj.pred[e.ix])*e.scale,float(max(obj.res))
            def previous():
                obj=ports.physical(x.reshape((24,)*3),solver,reciprocal=True,state_tolerance=TOL)
                return host(obj.waveform),float(obj.residual_max)
            pair=[('recycle',previous),('independent',current)]
            if (step+int(t[-1])+FREQ.index(e.f))%2:pair.reverse()
            d=dict(target=t,step=step,f=e.f,first=pair[0][0],nonzero=len(idx),setup_s=setup)
            start=solver.stats()
            values={}
            for label,fn in pair:
                sync();t0=clock()
                try:
                    value,maximum=fn()
                    d[label+'_res']=maximum
                    values[label]=value
                    archive[f'{label}_{step}_{e.f}']=value
                except ArithmeticError as exc:d[label+'_failure']=str(exc)
                sync();d[label+'_s']=clock()-t0
            end=solver.stats()
            for k in ('fallback_rhs','fp64_audit_seconds','gpu_state_seconds','block_arnoldi_rhs','warm_start_rhs'):
                d[k]=end.get(k,0)-start.get(k,0)
            if len(values)==2:
                d['relative_wave_difference']=float(np.linalg.norm(values['independent']-values['recycle'])/
                                                    np.linalg.norm(values['independent']))
            d['ratio']=d['recycle_s']/d['independent_s']
            records.append(d)
            print(d,flush=True)
    np.savez_compressed(path/'replay.npz',**archive)
    save_json(path/'comparison.json',records)
    seal(path,'control_seal',['replay.npz','comparison.json'])
if __name__=='__main__':
    inputs();all_sealed()
    for t in TARGETS:
        replay(t)
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
    zip_file('recycle',[OUT/'recycle'])
    print('paired control done',flush=True)

