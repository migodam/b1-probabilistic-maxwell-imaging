"""Predict from each sealed material. The score stage needs every arm."""
import argparse,csv
from physics import *
from fresnel_dbim import _basis,_dipole_columns,transverse_dyadic
EVID=HERE/'evidence'
ARCHIVE=OLD/'colab_t4/fresnel_verified_sealed/iop_processed'
HIST=('cie','dbim','dbim_continuation')
OLD_SUMMARY=ROOT/'research/port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv'
def csvwrite(filename,rows):
    path=EVID/filename; path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        f=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        f.writeheader();f.writerows(rows)
def setup_held(t):
    folder=OUT/t/'held_operators'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'ready.json').exists():return
    start=time.perf_counter(); cpu=time.process_time()
    with np.load(OUT/t/'input/support.npz') as z: idx=z['idx']
    cal=Calibration.load(ONLINE/'calibration.json')
    with np.load(ONLINE/f'{t}_predict_keys.npz') as z: keys=z['keys']
    # Reconstruct all PP+TP keys, including co-polarized partners of TP.
    for f in np.unique(keys[:,0]):
        sel=keys[keys[:,0]==f]
        pp=sel.copy(); pp[:,-1]=0
        union,inverse=np.unique(np.r_[sel,pp],axis=0,return_inverse=True)
        inverse=inverse.ravel()
        # Same basis and point-dipole model as FresnelPorts, evaluated on the current support.
        geo=cal.geometry(N,L); points=geo.points[idx]; k=wave_number(f)
        assert geo.tx_mode=='plane'
        tk,src=np.unique(union[:,[1,2,4]],axis=0,return_inverse=True)
        rk,rec=np.unique(union[:,3],return_inverse=True)
        direction,phi,theta=_basis(tk[:,0]+geo.tx_az_offset_deg,tk[:,1])
        tx=(np.exp(-1j*k*(direction@points.T))[:,:,None]*np.where(tk[:,2,None]==0,phi,theta)[:,None,:]).reshape(len(tk),-1)
        rd,rp,_=_basis(rk+geo.rx_az_offset_deg,np.full(len(rk),90))
        tr=transverse_dyadic(geo.radius_m,k)
        rx=(_dipole_columns(points,rd,rp,geo.radius_m,k)/tr).reshape(len(rk),-1)
        # Direct test with a few legal PP and TP pairs, full geometry.
        sample=np.array([0,1,len(union)//2,len(union)//2+1])
        ref=FresnelPorts(geo,union[sample],np,np.complex128)
        def select(a):return a.reshape(len(sample),3,-1)[:,:,idx].transpose(0,2,1).reshape(len(sample),-1)
        assert np.max(abs(tx[src[sample]]-select(ref.tx_incident[ref.source_rows])))<1e-12
        assert np.max(abs(rx[rec[sample]]-select(ref.rx_incident[ref.receive_rows])))<1e-12
        assert abs(ref.rx_scale-geo.h**3*tr)<1e-14
        g=support_green(Kernel3(N,L,k),idx)
        np.savez(folder/f'{f}.npz',g=g,tx=tx,rx=rx,src=src,rec=rec,
                 scale=geo.h**3*tr,inverse=inverse)
    dump(folder/'ready.json',dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu))

def predict(t,arm):
    folder=OUT/t/arm
    if not (folder/'receipt.json').exists():raise RuntimeError('unsealed fit')
    if (folder/'readout.json').exists():return
    start=time.perf_counter(); cpu=time.process_time()
    cal=Calibration.load(ONLINE/'calibration.json')
    with np.load(folder/'sealed.npz') as z: idx=z['idx'];x=z['chi'].ravel()[idx]
    with np.load(ONLINE/f'{t}_predict_keys.npz') as z: keys=z['keys']
    wave=np.zeros(len(keys),complex)
    rmax=0
    for f in np.unique(keys[:,0]):
        mask=keys[:,0]==f
        with np.load(OUT/t/f'held_operators/{f}.npz') as z:b=S(**dict(z))
        j,r=exact(b.g,x,b.rx.T)
        rmax=max(rmax,r)
        phys=b.scale*(j.T@b.tx.T)[b.rec,b.src]
        direct,paired=np.split(phys[b.inverse],2)
        wave[mask]=cal.by_frequency[f].map_wave(direct,keys[mask,4],paired)
    assert np.isfinite(wave).all()
    np.savez_compressed(folder/'prediction.npz',keys=keys,waveform=wave)
    dump(folder/'readout.json',dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
         max_residual=rmax,setup=json.loads((OUT/t/'held_operators/ready.json').read_text())))
    print('Readout',t,arm,rmax,flush=True)

def keyed(t,path):
    """Independent physical-key join. Remove PP saturation via the canonical table."""
    with np.load(OLD/'scorer_raw'/f'{t}_held.npz') as z:
        keys,y,group=z['keys'],z['iop_scatter'],z['group']
    with np.load(path) as p:
        row={tuple(k):i for i,k in enumerate(p['keys'])}
        assert len(row)==len(p['keys'])==45927
        prediction=p['waveform'][np.asarray([row[tuple(k)] for k in keys])]
    def score(mask):
        d=prediction[mask]-y[mask]
        return dict(n=len(d),rel=float(norm(d)/norm(y[mask])),rms=float(norm(d)/np.sqrt(len(d))))
    grouped={}
    for g in np.unique(group):grouped.update({str(g)+'_'+k:v for k,v in score(group==g).items()})
    bytone=[dict(f_MHz=f,group=g,**score((group==g)&(keys[:,0]==f)))
           for g in np.unique(group) for f in np.unique(keys[group==g,0])]
    return grouped,bytone

def score():
    # No validation or reference measurements are opened until all fits and predictions exist.
    for t in TARGETS:
        for arm in ARMS:
            for file in ('receipt.json','sealed.npz','readout.json','prediction.npz'):
                assert (OUT/t/arm/file).is_file(),(t,arm,file)
    from fresnel_geometry_score import TARGETS as NAMES,FRAMES,nominal_fraction,_voxel_metrics,_section
    report=[]; historic=[]; curves=[]; inner=[]; bytone=[]; arrays={}; slices=[]
    with OLD_SUMMARY.open() as fp: oldrows=list(csv.DictReader(fp))
    for t in TARGETS:
        nm=NAMES[t];frame=FRAMES[nm]; truth=nominal_fraction(nm,N,L*1e3)
        arrays[t+'_ref']=truth*(frame['epsilon']-1)
        cal=Calibration.load(ONLINE/'calibration.json')
        fitkeys,fy=load_fit(t)
        for arm in (*ARMS,*HIST):
            old=arm in HIST
            folder=(ARCHIVE if old else OUT)/t/arm
            group,tones=keyed(t,folder/'prediction.npz')
            common=dict(target=nm,arm=arm)
            bytone += [dict(**common,**r) for r in tones]
            if old:
                prev=next(s for s in oldrows if (s['view'],s['target'],s['arm'])==('iop_processed',nm,arm))
                for name in ('out_tp','in_tp','cross_only','in_pp','out_pp'):
                    assert abs(group[name+'_rel']-float(prev[name+'_rel_l2']))<1e-6
                with np.load(folder/'material.npz') as z: chi=z['epsilon_real'].astype(float)-1
                row=dict(**common,fit=float(prev['archived_training_rel_l2']),wall=float(prev['fit_elapsed_s']),
                         steps=prev['CIE_I_stage_steps'] if arm=='cie' else prev['optimiser_accepted'],stop=prev['stop'],
                         solver=prev['solver'],nonfit_s=float(prev['total_elapsed_s'])-float(prev['fit_elapsed_s']))
                if arm=='cie':
                    rec=json.loads((folder/'sealed_receipt.json').read_text())
                    dump(EVID/f'{t}_t4_cie.json',dict(steps=rec['fit_receipt']['cie_timed_receipt'],
                                                     stages=rec['fit_receipt']['cie_stages']))
            else:
                rec=json.loads((folder/'receipt.json').read_text())
                pp=json.loads((folder/'readout.json').read_text())
                with np.load(folder/'sealed.npz') as z:
                    chi=z['chi']; idx=z['idx']
                    arrays[t+'_'+arm+'_proposals']=z['proposals']
                    arrays[t+'_idx']=idx
                    # Reapply instrument to stored uncalibrated, sorted physical direct waves.
                    ifit=np.concatenate([np.flatnonzero(fitkeys[:,0]==f) for f in FIT_MHZ])
                    p=z['fit_wave']; check=np.empty_like(p)
                    for f in FIT_MHZ:
                        m=fitkeys[ifit,0]==f
                        check[ifit[m]]=cal.by_frequency[f].map_wave(p[m],fitkeys[ifit[m],4])
                    assert abs(norm(check-fy)/norm(fy)-rec['fit'])<1e-10
                steps=rec['history']
                for h in steps:curves.append(dict(**common,**h))
                for h in rec['states']:inner.append(dict(**common,**h))
                done=[h for h in steps if h['kind'] in ('auxiliary','tangent') and h['wall']<=CAP]
                audits=[h for h in steps if h['kind']=='audit']
                accepted=[h for h in audits if h['accepted']]
                assert all(h['wall']<=CAP and h['residual']<1e-5 for h in accepted)
                assert rec['fit']==min(h['fit'] for h in steps if 'fit' in h and h['wall']<=CAP)
                active_fraction=np.sort(truth.ravel()[idx])[::-1]
                intersection=np.cumsum(active_fraction)
                union=truth.sum()+np.arange(1,len(idx)+1)-intersection
                active_iou=float(np.max(intersection/union))
                active_lower=float(np.sqrt(max(0.,1-norm(active_fraction)**2/norm(truth)**2)))
                row=dict(**common,fit=rec['fit'],wall=rec['wall'],cpu=rec['cpu'],setup_wall=rec['setup']['setup_wall'],
                         support_iou_ceiling=active_iou,support_relative_l2_floor=active_lower,
                         steps=len(done),stage=max([h.get('stage',0) for h in done],default=0),
                         last_coefficient_rms=done[-1].get('coefficient_rms') if done else None,
                         audits=len(audits),accepted=len(accepted),best_step=rec['best_step'],
                         best_s=accepted[-1]['wall'] if accepted else 0.,stop=rec['stop'],
                         max_train_residual=max([h['residual'] for h in audits],default=0.),
                         readout_shared_s=pp['setup']['wall'],readout_s=pp['wall'],readout_cpu=pp['cpu'],
                         max_hold_residual=pp['max_residual'])
            for axis,coord in enumerate(frame['slices_mm']):
                frac,section,outline=_section(nm,chi,L*1e3,axis,coord)
                arrays[t+f'_slice{axis}']=frac*(frame['epsilon']-1)
                arrays[t+f'_outline{axis}']=outline
                score2=_voxel_metrics(section,frame['epsilon']-1,frac,(L*1e3/N)**2)
                slices.append(dict(**common,axis='xyz'[axis],coordinate_mm=coord,**score2))
            metrics=_voxel_metrics(chi,frame['epsilon']-1,truth,(L*1e3/N)**3)
            if old:
                assert abs(metrics['iou_in_box']-float(prev['iou_volume']))<1e-5
                assert abs(metrics['real_contrast_relative_l2']-float(prev['contrast_rel_l2']))<1e-5
            arrays[t+'_'+arm]=chi
            row.update(group);row.update(metrics)
            (historic if old else report).append(row)
            print(nm,arm,'fit/outTP/chi/IoU',*[round(row[name],4) for name in
                  ['fit','out_tp_rel','real_contrast_relative_l2','iou_in_box']],flush=True)
    for name,rows in [('summary',report),('original_t4',historic),('timecourse',curves),
                      ('inner',inner),('held_by_frequency',bytone),('slices',slices)]:
        csvwrite(name+'.csv',rows)
    np.savez_compressed(EVID/'materials.npz',**arrays)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['prepare','predict','score','all'])
    a.add_argument('--targets',nargs='+',default=TARGETS,choices=TARGETS)
    a.add_argument('--arms',nargs='+',default=ARMS,choices=ARMS)
    args=a.parse_args()
    if args.stage in ('prepare','all'):
        for t in args.targets:setup_held(t)
    if args.stage in ('predict','all'):
        for t in args.targets:
            for arm in args.arms:predict(t,arm)
    if args.stage in ('score','all'):score()
