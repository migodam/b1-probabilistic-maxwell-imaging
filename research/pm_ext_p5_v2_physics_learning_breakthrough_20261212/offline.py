"""Post-seal score all points including adverse examples. No online module imports this one."""
from ports import *
# Resolve the study-specific seal before the parent benchmark's homonym.
sys.path.insert(0,str(U))
from seal import expected
from score import material_reference,material_metrics,wave_metrics
from scipy.stats import chi2
from scipy.ndimage import label
from acquire import rotate_z
def getcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def check():
    lock=json.loads((E/'lock.json').read_text())
    s=json.loads((E/'prediction_seal.json').read_text())
    assert s['complete'] and s['policy']==lock
    paths=expected(lock)
    assert s['files']==[p.name for p in paths] and all(p.is_file() for p in paths)
    assert s['count']==len(paths)*len(lock['endpoints'])
    return lock,paths
def struct(name,fine,x):
    q=x>=.30
    g=fine>=.30
    z=label(q)[0]
    info=dict(components=int((np.bincount(z.ravel())[1:]>=8).sum()),
        native_l2=rel(x,fine),native_iou=float((q&g).sum()/max(1,(q|g).sum())),
        native_volume=float(q.sum()/max(1,g.sum())),peak=float(x.max()))
    if name=='eccentric_core_shell':
        core=fine>3.9
        high=x>=2.95
        info.update(core_mean=float(x[core].mean()),core_truth=float(fine[core].mean()),
           core_iou=float((high&core).sum()/(high|core).sum()),core_error=float(abs(x[core].mean()-fine[core].mean())))
    if name in ('graded_shell','hollow_cube'):
        axis=(np.arange(24)+.5-12)*1.25/24
        u=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1)
        if name=='hollow_cube':
            area=(abs(rotate_z(u-[-.013,.021,-.017],.17))<[.245,.240,.263]).all(axis=-1)
        else:
            v=rotate_z(u-[-.024,.021,-.025],.31)-[.101,-.034,.032]
            area=((v/[.154,.181,.133])**2).sum(axis=-1)<1
        info.update(void_fill=float(q[area].mean()),void_truth=float(g[area].mean()),
             void_excess=float(abs(q[area].mean()-g[area].mean())),void_mean=float(x[area].mean()))
    return info
def score(name,snr,arm,stage,truth,x,mat,h1,h2,costs):
    coarse=truth['x_projected'];fine=truth['x_fine']
    metrics=material_metrics(x,coarse,fine,material_reference(coarse,fine))
    repeat=np.kron(x,np.ones((2,2,2)))
    native=mat if len(mat)==24 else repeat
    info=struct(name,fine,native)
    cinfo=struct(name,fine,repeat)
    ret=dict(target=name,snr=snr,arm=arm,stage=stage,**costs)
    ret["decision_peak"]=float(np.max(x))
    ret.update(metrics);ret.update(info);ret.update({'projected_'+k:v for k,v in cinfo.items()})
    for k,pred in [('h1',h1),('h2',h2)]:
        held=truth[f'{k}_{snr}']
        sig=float(truth[f'{k}_sigma_{snr}'])
        ret.update(wave_metrics(k,pred,held,truth[k+'_clean'],truth[k+'_blank'],sig))
        n=ret[k+'_count']
        assert n=={'h1':768,'h2':240}[k]
        v,t=(take_upper(pred),take_upper(held)) if k=='h2' else (pred,held)
        ret[k+'_raw_rel']=rel(v,t)
        ret[k+'_limit']=np.sqrt(chi2.ppf(.995,2*n)/(2*n))
        ret[k+'_thermal']=int(ret[k+'_sigma']<=ret[k+'_limit'])
    ret['thermal']=ret['h1_thermal']*ret['h2_thermal']
    ret['imaging']=int(ret['rel_l2']<=.30 and ret['iou_30']>=.70)
    ret['waves']=int(ret['h1_sigma']<=9 and ret['h2_sigma']<=12)
    ret['joint4']=ret['imaging']*ret['waves']
    ret['native4']=int(ret['rel_l2']<=.30 and ret['native_iou']>=.70)*ret['waves']
    return ret
def ceiling(name,fine):
    fg=fine>=.30
    counts=fg.reshape(12,2,12,2,12,2).sum((1,3,5))
    t=np.r_[0,np.cumsum(np.sort(counts.ravel())[::-1])]
    u=fg.sum()+8*np.arange(len(t))-t
    m=int(np.argmax(t/u))
    return dict(target=name,coarse_blocks=m,intersection=int(t[m]),union=int(u[m]),
                maximum=float(t[m]/u[m]),attainable=int(t[m]/u[m]>=.70))
def run():
    lock,paths=check()
    rows=[];limits=[]
    for name in TARGETS:
        with np.load(SRC/'vault'/f'{name}.npz',allow_pickle=False) as truth:
            limits.append(ceiling(name,truth["x_fine"]))
            for sn in (70,80):
                for a,method in [('PM','pm_one_stage'),('Fisher','vvna_passive_cov')]:
                    with np.load(SRC/'predictions'/f'{name}_{sn}_{method}.npz',allow_pickle=False) as p:
                        for k,b in enumerate(('fast','full')):
                            def val(key):return float(p[key][k])
                            info=dict(charged_s=val('charged_seconds'),online_s=val('seconds'),fit_sigma=val('train_coded_wave_sigma'),
                                      forecast_s=val('prediction_seconds'),grid=12)
                            x=p['x'][k]
                            rows.append(score(name,sn,a,b,truth,x,x,p['h1'][k],p['h2'][k],info))
                for arm in lock['arms']:
                    path=J/'panel'/f'{name}_{sn}_{arm}.npz'
                    log=json.loads(path.with_suffix('.json').read_text())
                    with np.load(path,allow_pickle=False) as p:
                        for tag in lock['endpoints']:
                            data=[p[tag+'_'+key] for key in ['x','material','h1','h2']]
                            rows.append(score(name,sn,arm,tag,truth,*data,dict(device=log['backend'],hardware=log['machine']['hardware'],**log['endpoints'][tag])))
    keys={(r['target'],r['snr'],r['arm'],r['stage']):r for r in rows}
    pairs=[]
    for r in rows:
        n,s,a,b=[r[k] for k in ('target','snr','arm','stage')]
        pm=keys[n,s,'PM','full']
        r['speed_ratio']=pm['charged_s']/r['charged_s']
        r['speed3']=int(r['speed_ratio']>=3)
        r['speed5']=int(r['speed_ratio']>=5)
        r['time80']=int(r['charged_s']<=80)
        r['structure']=int(all(r[k]<=pm[k]+1e-10 for k in ('core_error','void_excess') if k in r) and
                           r.get('core_iou',1)+1e-10>=pm.get('core_iou',1))
        r['joint']=r['joint4']*r['speed3']*r['time80']*r['structure']
        if a=='A':
            for arm,tag in [('C',b),('INIT',b),('PM','full'),('Fisher','full'),('RAW',b)]:
                ref=keys[n,s,arm,tag]
                item=dict(target=n,snr=s,stage=b,baseline=arm)
                for k in ('rel_l2','iou_30','h1_sigma','h2_sigma','charged_s','native_l2','native_iou','target_interior_rel_l2','background_rms'):
                    item[k]=r[k]-ref[k]
                item['speed']=ref['charged_s']/r['charged_s']
                item['wins4']=int(item['rel_l2']<0 and item['iou_30']>0 and item['h1_sigma']<0 and item['h2_sigma']<0)
                pairs.append(item)
    write_csv(E/'ceilings.csv',limits)
    write_csv(E/'scores.csv',rows)
    write_csv(E/'paired.csv',pairs)
    agg=[]
    for s,a,b in sorted(set((r['snr'],r['arm'],r['stage']) for r in rows)):
        group=[r for r in rows if (r['snr'],r['arm'],r['stage'])==(s,a,b)]
        assert len(group)==6
        item=dict(snr=s,arm=a,stage=b)
        for key in ('rel_l2','fine_rel_l2','iou_30','native_iou','native_l2','h1_sigma','h2_sigma','target_interior_rel_l2',
                    'background_rms','volume_ratio','native_volume','fit_sigma','charged_s','online_s','forecast_s','speed_ratio',
                    'layer_s','refine_s','fine_s','bps_net_s','prox_s','qp_s','state_calls','green_rhs'):
            if key in group[0]:
                v=[r[key] for r in group]
                item[key]=float(np.median(v));item[key+'_mean']=float(np.mean(v))
        for k in ('imaging','waves','joint4','native4','speed3','speed5','time80','joint','thermal','alert'):
            if k in group[0]:item[k]=int(sum(r[k] for r in group))
        agg.append(item)
    write_csv(E/'summary.csv',agg)
    print(len(rows),'rows',len(pairs),'paired comparisons')
if __name__=='__main__':run()
