"""Offline scoring. No label is accessed until all new open scans have been locked."""
from study import *
from run_open import verify,digest,pred
from ledger import entries,oid,source_name
from io_utils import save,read,relative,up
from score import material_metrics,material_reference,wave_metrics,upper_triangle,rms
from evaluate_open import raw,structure
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from functools import lru_cache
import json

def verify_all():
    main=verify()
    import nofeedback
    nofeedback.seal(verify=True)
    native=json.loads((W/'native/seal.json').read_text())
    assert native['complete'] and len(native['files'])==192
    for key,record in native['files'].items():
        for field in ('pred','audit','legal'):
            folder=W/'native' if field=='legal' or record['folder']=='native' else W
            assert digest(folder/field/(key+'.npz'))==record[field]
    assert (W/'wiring/seal.json').exists()
    wire=json.loads((W/'wiring/seal.json').read_text())
    assert len(list((W/'wiring/pred').glob('*.npz')))==24
    for n in OBJECTS:
        for s in SNRS:
            k=f'{n}_s{s}_k24_wire'
            for group in ('legal','pred','audit'):
                f=W/'wiring'/group/(k+'.npz')
                assert f.exists() and digest(f) in json.dumps(wire)
    return main

@lru_cache(None)
def coords(n):
    return (np.indices((n,n,n)).reshape(3,-1).T-(n-1)/2)*1.25/n
def center(x):
    return np.maximum(x.ravel(),0.)@coords(x.shape[0])/max(x.sum(),1.e-30)
def hits(x,truth):
    u=truth['centers']
    # Collapse flat connected maxima, without querying their proximity to a label.
    mask=(x>=.30)&(maximum_filter(x,size=3,mode='nearest')==x)
    labs,n=label(mask,np.ones((3,3,3),int))
    peaks=np.asarray([coords(12)[labs.ravel()==j].mean(0) for j in range(1,n+1)]).reshape(-1,3)
    distance=cdist(u,peaks)
    a,b=linear_sum_assignment(np.where(distance<=.15,distance,10.))
    passed=distance[a,b]<=.15
    core=[];resp=[]
    for j,mask in enumerate(truth['core_masks']):
        v=truth['core_values'][j]
        idx=np.flatnonzero(a==j)
        q=int(b[idx[0]]) if idx.size and passed[idx[0]] else None
        core.append(dict(component=j+1,matched=q is not None,estimate_mean=x[mask].mean(),
          true_level=v,core_ratio=x[mask].mean()/v,core_voxels=int(mask.sum()),
          nearest_peak_lambda=distance[j].min() if n else '',match_distance_lambda=distance[j,q] if q is not None else ''))
        resp.append(x[mask].mean()/v)
    return dict(missed=len(u)-int(passed.sum()),n_anomalies=len(u),n_peaks=n,
       unassigned_peaks=n-int(passed.sum()),all_detected=bool(passed.sum()==len(u)),
       peak_error=float(np.min(np.linalg.norm(coords(12)[x.argmax()]-u,axis=1))),
       matched_error=distance[a,b][passed].mean() if passed.any() else '',
       core_ratio=np.mean(resp),core_relative_l2=np.sqrt(np.mean((1-np.array(resp))**2))),core

def metrics(n,s,z,truth):
    x=z['x'];fine=truth['x_fine'];coarse=truth['x_projected']
    ref=material_reference(coarse,fine)
    m=material_metrics(x,coarse,fine,ref)
    m.update(structure(n,x,fine))
    u=up(x);roi=fine>=.30;fg=u>=.30
    fp=(~roi & fg).sum()
    common=coords(12)
    m.update(centroid_error=np.linalg.norm(center(x)-center(fine)),
          fpr=fp/(~roi).sum(),fdp=fp/max(1,fg.sum()),tpr=(roi&fg).sum()/roi.sum(),
          inside_rel_l2_30=relative(u[roi],fine[roi]),bg_rms_30=rms(u[~roi]),
          target_volume_fraction=roi.mean(),pred_volume_fraction=fg.mean(),
          peak_error=np.min(cdist(common[x.argmax():x.argmax()+1],coords(24)[fine.ravel()>=.90*fine.max()])),
          core_ratio=u[fine>=.90*fine.max()].mean()/fine[fine>=.90*fine.max()].mean())
    components=[]
    if n in SPARSE:
        info,components=hits(x,truth);m.update(info)
    for h in ('h1','h2'):
        a=z[h],truth[f'{h}_{s}'],truth[f'{h}_clean'],truth[f'{h}_blank'],float(truth[f'{h}_sigma_{s}'])
        m.update(raw(h,*a,tri=(h=='h2')))
        w=wave_metrics(h,*a)
        assert abs(w[h+'_contrast_relative']-m[h+'_noisy_contrast_relative'])<1.e-12
        assert w[h+'_count']==(768 if h=='h1' else 240)
        m.update(w)
    return m,components

def locations(q,t):
    x=t['x_projected'].reshape(6,2,6,2,6,2).mean(axis=(1,3,5)).ravel()
    u=t.get('centers',coords(6)[x>=.3])
    for i,p in enumerate(q.get('posterior',[])):
        peak=coords(6)[p.argmax()]
        yield dict(round=i+1,prefix=int(q['prefix'][i]),committed=int(q['committed'][i]),
           peak_error=float(np.linalg.norm(u-peak,axis=1).min()),centroid_error=np.linalg.norm(p@coords(6)-center(t['x_fine'])),
           mass_truth=float(p[x>=.30].sum()),support_fraction=float((x>=.30).mean()),
           variance_before=q['var_before'][i].sum(),variance_after=q['var_after'][i].sum(),
           peak_x=peak[0],peak_y=peak[1],peak_z=peak[2])

def folderkey(a):
    name,s,k,b=a
    t=key(name,s,k,b.removesuffix('_native'))
    folder=W/'wiring' if b=='wire' else W/'native' if b=='serial_native' else W
    return folder,t
def result(a):
    folder,t=folderkey(a)
    return load(folder/'pred'/(t+'.npz'))
def assess():
    main=verify_all()
    print('Verified complete primary, native, and connection panels.')
    originals=[];first_cap=[];corrections=[];records=[];details=[];loc=[];cert=[];priorrows=[]
    # Verify the historical table independently from the saved predictions.
    baseline=read(U.parent/'port_maxwell_highres_3d_benchmark_20261211/evidence/highres_3d_scores.csv')
    for n in OBJECTS:
        t=load(source(n)/'vault'/(n+'.npz'))
        if n in TARGETS:
            for s in SNRS:
                for method in ('pm_one_stage','vvna_passive_cov','vvna_free_unweighted'):
                    filename=f'{n}_{s}_{method}.npz'
                    old=load(SOURCE/'predictions'/filename)
                    m,_=metrics(n,s,{field:old[field][1] for field in ('x','h1','h2')},t)
                    row,=[r for r in baseline if r['target']==n and r['snr_db']==s and r['method']==method and r['budget']=='full']
                    for f in ('rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative'):
                        assert abs(row[f]-m[f])<1e-10,(n,s,method,f,row[f],m[f])
                    priorrows.append(dict(target=n,snr=s,arm=method,k=24,source=filename,**m))
        for a,path in entries():
            if a[0]!=n:continue
            _,s,k,b=a
            folder,stem=folderkey(a)
            z=result(a);d=load(folder/'audit'/(stem+'.npz'))
            q=load(path)
            assert np.array_equal(z['input_codes'],q['codes']) and np.array_equal(z['input_y'],q['y'])
            assert np.allclose(z['input_sigma'],q['sigma'],rtol=0,atol=0)
            assert d['audit_ok']
            successful=bool(d['converged']) and bool(z['converged'])
            info=dict(observation_id=oid(*a),target=n,panel=panel(n),snr=s,k=k,arm=b,budget_s=2*k)
            c={f:z[f].item() for f in ('setup_s','fit_s','predict_s','cpu_s','mvp','nfev','objective',
              'train_rms_sigma','kkt','kkt_raw','model_step','model_drop_bound','max_resid','segments','stop','four_trials')}
            c.update({'audit_'+f:d[f].item() for f in ('converged','objective','kkt','kkt_raw','model_step','model_drop_bound','max_resid',
                     'objective_rel','h1_rel','h2_rel','train_rel','s_fit_rel','mvp','wall_s','cpu_s')})
            c['original_name']=main['source'].get(stem,stem)
            c['shared_input']=b=='pipe_native' or c['original_name']!=stem
            c['backend']=os.environ.get('P7V2_BACKEND','M4' if b=='wire' or OBJECTS.index(n)%6<3 else 'i9')
            c['corrected']='refine_trials' in z
            c['correction_backend']=os.environ.get('P7V2_BACKEND','M4') if c['corrected'] else ''
            c['initial_audit_wall_s']=0.
            c['initial_audit_cpu_s']=0.
            c['initial_audit_mvp']=0
            c['refine_cpu_s']=float(z.get('refine_cpu_s',0))
            c['refine_trials']=int(z.get('refine_trials',0))
            m,parts=metrics(n,s,z,t)
            for cap,field in ((16,'x_ref'),(40,'x40')):
                m[f'rel_l2_at_{cap}']=relative(z[field],t['x_projected'])
            if c['corrected']:
                root=folder/('before' if b=='wire' else 'pre_refine')
                original=c['original_name']+'.npz'
                before=load(root/'pred'/original)
                test=load(root/'audit'/original)
                assert np.array_equal(before['input_y'],q['y'])
                assert np.array_equal(before['input_codes'],q['codes'])
                assert digest(root/'pred'/original)==str(test['sha256'])
                m0,_=metrics(n,s,before,t)
                ok0=bool(before['converged'] and test['converged'] and test['audit_ok'])
                assert not ok0
                c['initial_audit_wall_s']=float(test['wall_s'])
                c['initial_audit_cpu_s']=float(test['cpu_s'])
                c['initial_audit_mvp']=int(test['mvp'])
                corrections.append(dict(**info,first_stop=before['stop'].item(),nfev_before=before['nfev'].item(),
                     original_converged=ok0,final_converged=successful,rel_change_x=relative(z['x'],before['x']),
                     objective_before=before['objective'].item(),objective_after=c['objective'],
                     **{f+tag:k[f] for f in ('rel_l2','iou_30','h1_noisy_contrast_relative','h2_noisy_contrast_relative')
                        for tag,k in [('_before',m0),('_after',m)]}))
            else:
                m0=m;ok0=successful
            c['precision_blocks']=int(z.get('precision_block',int(c['corrected'])))
            for tag,extra in [('wall_s','wall'),('cpu_s','cpu'),('mvp','mvp')]:
                c['initial_audit_'+tag]+=float(z.get('extra_'+extra+'_audit',0.))
            if c['precision_blocks']>1:
                stem0=c['original_name']+'.npz'
                capfolder=folder/'precision'
                p0=capfolder/'pred'/stem0
                chk=load(capfolder/'audit'/stem0)
                assert digest(p0)==str(chk['sha256'])
                z0=load(p0)
                assert np.array_equal(z0['input_y'],q['y'])
                assert not (z0['converged'] and chk['converged'] and chk['audit_ok'])
                mcap,_=metrics(n,s,z0,t)
                first_cap.append(dict(**info,converged=False,**mcap))
            else:first_cap.append(dict(**info,converged=successful,**m))
            originals.append(dict(**info,converged=ok0,**m0))
            records.append(dict(**info,converged=successful,**m,**c))
            cert.append(dict(**info,converged=successful,**c))
            for r in parts:details.append(dict(**info,**r))
            for r in locations(q,t):loc.append(dict(**info,**r))
        print(n,len(records),flush=True)
    assert len(records)==816 and len(priorrows)==36
    if corrections:save(EV/'corrections.csv',corrections)
    for name,rows in [('initial_scores',originals),('first_precision_scores',first_cap),('scores',records),('component_hits',details),('localizer',loc),
                       ('solver_receipts',cert),('historical',priorrows)]:save(EV/(name+'.csv'),rows)
if __name__=='__main__':assess()
