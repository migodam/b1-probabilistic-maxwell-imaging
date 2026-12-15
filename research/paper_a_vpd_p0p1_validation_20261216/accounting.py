"""Group costs. Shared work is counted once. No cost is assigned per image."""
from diagnostics import *
from collections import defaultdict
import json
def cash():
    data=[];full=[];allfits=[];proof=[];summ=[]
    for g in ['Y','Y60','H','E','E0','YI']:
        batch=rows(g+'_costs');allfits.extend(batch)
        summ.extend(rows(g+'_summary'))
        check=rows(g+'_replay_checks')
        def peak(d,k):return max(float(z[k]) for z in d)
        proof.append(dict(group=g,solutions=len(check),max_raw_replay_difference=peak(check,'replay_difference'),
            max_error_identity=peak(check,'error_identity'),noise_radius_error=peak(check,'noise_error'),
            max_training_residual_equation=peak(batch,'max_residual'),max_replay_residual_equation=peak(batch,'replay_error')))
        def total(x,k):return sum(float(z[k]) for z in x)
        for a,b in sorted({(v['device'],v['instrument']) for v in batch}):
            group=[v for v in batch if v['device']==a and v['instrument']==b]
            entry=dict(group=g,instrument=b,device=a,role='primary' if g not in ('E0','Y60','YI') else 'supplement')
            for arm in arms(b)+['all']:
                c=[v for v in group if v['method']==arm or arm=='all']
                assert c
                q=dict(**entry,method=arm,batches=len(c),count=3*len(c),wall_s=total(c,'wall_s'),setup_s=total(c,'setup_once_s'),
                      save_s=total(c,'save_s'),replay_s=total(c,'replay_s'),replay_setup_s=total(c,'replay_setup_s')+total(c,'replay_pack_s'),
                      longest_s=peak(c,'wall_s'),timeouts=sum(v['stop']=='timeout' for v in c),
                      gpu_peak_MB=peak(c,'gpu_mb'),host_peak_MiB=peak(c,'process_peak_mib'),calls=int(total(c,'paid')))
                (full if arm=='all' else data).append(q)
    assert len(allfits)==512 and sum(int(x['batches']) for x in full if x['role']=='primary')==444
    assert len(summ)==256 and len({(v['instrument'],v['method'],v['band'],v['input']) for v in summ})==256
    write('costs_by_device',full);write('costs_by_method',data);write('endpoint_checks',proof)
    write('summary_all',summ)
    a=[]
    for key in ['primary','supplement','all']:
        r=[v for v in full if v['role']==key or key=='all']
        a.append(dict(role=key,**{k:sum(z[k] for z in r) for k in ['batches','count','wall_s','setup_s','save_s','replay_s','replay_setup_s','timeouts','calls']},
                    **{k:max(z[k] for z in r) for k in ['longest_s','gpu_peak_MB','host_peak_MiB']}))
    write('cost_totals',a)
    print(*a,sep='\n')
def cross():
    a=rows('E_results');b=rows('E0_results')
    out=[]
    for u,v in zip(a,b):
        assert bykey(u)[1:]==bykey(v)[1:]
        row=dict(object=u['object'],band=u['band'],method=u['method'])
        for k in ['fine_rel','fine_iou','H1','H2','joint','waves','peak']:
            row[k+'_original']=v[k];row[k+'_extended']=u[k]
            row[k+'_change']=float(u[k])-float(v[k])
        out.append(row)
    write('box_pairs',out)
    pts=[]
    for g in ['E','Y','H']:
        vals=rows(g+'_results')
        for i in range(1,7):
            v=next(r for r in vals if r['object']==g+str(i).zfill(2))
            with np.load(FOLD/'offline'/(v['object']+'.npz')) as z:meta=json.loads(str(z['meta']))
            pts.append(dict(object=v['object'],family=v['family'],epsilon_design=meta['peak'],epsilon_grid_max=1+float(v['true_peak']),
              seed=meta['seed'],noise_seed=meta['seed']+100000000,occupied_fraction=v['true_volume'],L2_floor=v['floor'],IoU_ceiling=v['ceiling']))
    write('materials',pts)
    history=[]
    for g in ['Y','E','H','Y60','E0','YI']:
        v=rows(g+'_results')
        for r in v:
            if r['method']!='Probe':continue
            tag,b,c,_,obj=bykey(r); m='Probe'
            key=f"{tag}_{b}_{c}_{r['batch']}"
            meta=json.loads(fit(key,m).with_suffix('.json').read_text())
            val=np.asarray(meta['scores'])[int(r['row'])]
            peaks=[0,.25,.5,1,1.5,3,6,12]
            k=val.min(0).argmax()
            q=next(q for q in v if bykey(q)==(tag,b,c,'VPD',obj))
            history.append(dict(group=g,id=r['id'],input=c,band=b,object=obj,instrument=tag,peak=peaks[k],
                worst_at_peak=val.min(0)[k],lowest_tone=int(val[:,k].argmin()+1),
                **{'minimum_'+str(h).replace('.','p'):val.min(0)[j] for j,h in enumerate(peaks)},
                L2_change=float(r['fine_rel'])-float(q['fine_rel']),joint_change=int(r['joint'])-int(q['joint'])))
    write('peak_selection',history)
if __name__=='__main__':cash();cross()
