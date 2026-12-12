"""Forecast-only pass. Requires every saved material and all fit receipts."""
import argparse
from engine import (np,epoch,cpu,clock,ACTIVE,ARMS,IDS,SCHEDULE,DATA,OUT,read_json,write_json,
                    save_npz,make_model,H2_FREQUENCY,audit,z_to_s,load,loads,threadpool_limits)

def bare():
    # This process cannot change any fitted voxel. For this modal geometry the
    # empty feed impedance is identical on both grids; see geometry._modal_feed.
    receipt=read_json(OUT/'materials.json')
    assert receipt['complete'] and len(receipt['rows'])==18 and receipt['ids']==IDS
    if (OUT/'seal.json').exists():
        raise FileExistsError('Already sealed')
    start,p=clock(),cpu()
    with np.load(OUT/'materials.npz',allow_pickle=False) as a:
        x=a['x'].copy()
        assert list(a['ids'])==IDS and tuple(a['arms'])==ARMS and x.shape==(6,3,216)
    g=read_json(DATA/'contract.json')
    f1=make_model(g['geometry'],1.,holdout=True,geometry_config=g['geometry_config'])
    f2=make_model(g['geometry'],H2_FREQUENCY,geometry_config=g['geometry_config'])
    setup_s,setup_cpu=clock()-start,cpu()-p
    active=ACTIVE[4]
    s1=np.empty((6,3,14,14),complex)
    s2=np.empty((6,3,12,12),complex)
    info={}
    for i in range(6):
        for arm in reversed(SCHEDULE[i]):
            j=ARMS.index(arm)
            t,c=clock(),cpu()
            z1,_,e1=audit(f1,x[i,j])
            z2,_,e2=audit(f2,x[i,j])
            s1[i,j]=z_to_s(z1)[0]; s2[i,j]=z_to_s(z2)[0]
            sv1,sv2=float(np.linalg.norm(s1[i,j],2)),float(np.linalg.norm(s2[i,j],2))
            assert max(sv1,sv2)<=1+1e-8
            info[i,j]=dict(h1_sv=sv1,h2_sv=sv2,readout_s=clock()-t,readout_cpu_s=cpu()-c,h1_state=e1,h2_state=e2)
    save_npz(OUT/'bare.npz',dict(s1=s1,s2=s2,x=x,z_h1_empty=f1._feed,z_h2_empty=f2._feed))
    for row in receipt['rows']:
        i,j=IDS.index(row['object_id']),ARMS.index(row['arm'])
        row.update(info[i,j])
        row['fit_cpu_s']=row['fit_cpu_ex_setup_s']+receipt['fit_setup_cpu']
    receipt.update(bare_at_epoch_s=epoch(),bare_setup_s=setup_s,bare_setup_cpu=setup_cpu,
                   bare_s=clock()-start,bare_cpu_s=cpu()-p)
    write_json(OUT/'bare.json',receipt)

def assemble():
    # The original packet places the *design* alongside protected arrays.
    # After freezing both bare S matrices, only the nominal new codes are loaded.
    receipt=read_json(OUT/'bare.json')
    if (OUT/'seal.json').exists():
        raise FileExistsError('Already sealed')
    assert receipt['complete'] and len(receipt['rows'])==18 and receipt['ids']==IDS
    start,p=clock(),cpu()
    with np.load(OUT/'bare.npz',allow_pickle=False) as a:
        x,s1,s2,z1,z2=[a[k] for k in ('x','s1','s2','z_h1_empty','z_h2_empty')]
    assert x.shape==(6,3,216) and s1.shape==(6,3,14,14) and s2.shape==(6,3,12,12)
    active=ACTIVE[4]
    setup_s,setup_cpu=receipt['bare_setup_s'],receipt['bare_setup_cpu']
    t_asm,c_asm=clock(),cpu()
    with np.load(DATA/'sealed.npz',allow_pickle=False) as src:
        code=src['h2_code']
    assert code.shape==(8,8) and np.isin(code,[0,1,2]).all()
    gamma=loads(code,frequency=H2_FREQUENCY)
    h1=s1[...,np.array([12,13])[:,None],active]
    setup_s+=clock()-t_asm
    setup_cpu+=cpu()-c_asm
    h2=np.empty((6,3,8,4,4),complex)
    for row in receipt['rows']:
        i,j=IDS.index(row['object_id']),ARMS.index(row['arm'])
        t,c=clock(),cpu()
        h2[i,j]=load(s2[i,j],active,gamma)[0]
        row['readout_s']+=clock()-t
        row['readout_cpu_s']+=cpu()-c
    assert h1.shape==(6,3,2,4) and np.isfinite(h1).all() and np.isfinite(h2).all()
    save_npz(OUT/'predictions.npz',dict(x=x.reshape(6,3,6,6,6),h1=h1,h2=h2,ids=IDS,arms=ARMS,
             h2_code=code,gamma=gamma,z_h1_empty=z1,z_h2_empty=z2))
    receipt.update(prediction_seal=True,forecast_at_epoch_s=epoch(),new_code_key='h2_code',
                   prediction_file='predictions.npz',readout_setup_s=setup_s,
                   readout_setup_cpu=setup_cpu,readout_batch_s=clock()-start+receipt['bare_s'],
                   readout_batch_cpu_s=cpu()-p+receipt['bare_cpu_s'])
    write_json(OUT/'seal.json',receipt)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--stage',choices=['bare','assemble','both'],default='both')
    stage=arg.parse_args().stage
    with threadpool_limits(limits=1):
        if stage in ('both','bare'):bare()
        if stage in ('both','assemble'):assemble()
