"""Offline only. Reuse the parent metrics and the original experimental conditions."""
from close import expected,lock,stages,clock_items,Z,K
from prefix import *
import itertools
from datetime import datetime,timezone
def verify():
    plan=lock()
    seal=json.loads((Z/'seal.json').read_text())
    batch=list(expected(plan))
    assert seal['complete'] and seal['decision']==plan and seal['stages']==stages(plan)
    assert seal['forecasts']==len(batch)*len(stages(plan))
    assert seal['files']==[p.relative_to(K).as_posix() for _,p in batch]
    for _,p in batch:
        assert p.is_file() and json.loads(p.with_suffix('.json').read_text())['lock']==plan
    return batch,plan
def properties(truth,z):
    ref=truth['x_fine']
    core,void,area=(truth[k+'_mask'].astype(bool) for k in ('core','void','feature'))
    info=dict(feature_mae=float(abs(z[area]-ref[area]).mean()),feature_recall=float((z[area]>=.3).mean()),
              feature_n=int(area.sum()))
    if core.any():
        high=z>=2.95
        info.update(core_mean=float(z[core].mean()),core_truth=float(ref[core].mean()),
          core_error=abs(float(z[core].mean()-ref[core].mean())),core_iou=float((high&core).sum()/(high|core).sum()))
    if void.any():
        assert not np.any(ref[void]>0)
        info.update(void_fill=float((z[void]>=.3).mean()),void_mean=float(z[void].mean()),void_n=int(void.sum()))
    return info
def summarize(rows):
    index=lambda r:(r['group'],r['snr'],r['arm'],r['stage'])
    out=[]
    for key in sorted(set(map(index,rows))):
        members=[r for r in rows if index(r)==key]
        assert len(set(t['target'] for t in members))==len(members)==6
        item=dict(zip(('group','snr','arm','stage'),key))
        for field in ('rel_l2 fine_rel_l2 iou_30 native_iou native_l2 h1_sigma h2_sigma h1_raw_rel h2_raw_rel '
             'target_interior_rel_l2 background_rms volume_ratio native_volume fit_sigma charged_s online_s '
             'forecast_s speed_ratio dispatch_s gross_s layer_s refine_s fine_s bps_net_s prox_s qp_s mapping_s '
             'physics_s linear_s coarse_qp_s coarse_s accepted feature_mae feature_recall').split():
            if field not in members[0]:continue
            vals=[float(r[field]) for r in members if np.isfinite(r[field])]
            if not vals:continue
            item[field]=float(np.median(vals));item[field+'_mean']=float(np.mean(vals))
            item[field+'_n']=len(vals)
        for field in ('imaging waves joint4 native4 speed3 speed5 time80 joint thermal alert strict structure '
                      'dispatch80 process_joint').split():
            if field in members[0]:item[field]=int(sum(r[field] for r in members))
        out.append(item)
    return out
def main():
    batch,plan=verify()
    from offline import score,ceiling,getcsv
    from dev import assess,metrics
    results=[];pressure=[];limits=[];pieces=[];reference={}
    namekey=lambda r:(r['group'],r['target'],int(r['snr']),r['arm'],r['stage'])
    for r in getcsv(E/'scores.csv'):
        if (r['arm'],r['stage']) not in (('A','fine'),('PM','full'),('Fisher','full')):continue
        r.update(group='old')
        if r['arm']=='A':r.update(arm='V2')
        reference[namekey(r)]={k:(float(v) if k not in ('arm','target','device','hardware','stage','group','alert') else v)
                               for k,v in r.items() if v!=''}
    for ids,p in batch:
        g=ids['group'];name=ids['target'];sn=ids['snr'];a=ids['arm']
        log=json.loads(p.with_suffix('.json').read_text())
        if g=='stress':
            with np.load(J/'data/ood'/f"{ids['idx']:04d}.npz") as truth,np.load(p) as f:
                for tag in stages(plan):
                    mat=f[tag+'_material']
                    m=metrics(mat,{w:f[tag+'_'+w] for w in ('h1','h2')},truth)
                    coarse=assess(f[tag+'_x'],truth)
                    pressure.append(dict(**ids,stage=tag,family=str(truth['family']),**clock_items(log,tag),
                        **m,coarse_iou=coarse['iou'],peak_x=float(np.max(f[tag+'_x'])),
                        peak_gt=float(truth['x24'].max()),waves=int(m['h1']<=9 and m['h2']<=12)))
            continue
        vault=(SRC if g=='old' else J/'confirmation')/'vault'/(name+'.npz')
        with np.load(vault,allow_pickle=False) as truth,np.load(p) as arr:
            if sn==70 and a=='A':limits.append(dict(group=g,**ceiling(name,truth['x_fine'])))
            for tag in stages(plan):
                x,f,b1,b2=(arr[tag+'_'+key] for key in ('x','material','h1','h2'))
                r=score(name,sn,a,tag,truth,x,f,b1,b2,dict(group=g,**clock_items(log,tag)))
                if g=='new':
                    lifted=np.kron(x,np.ones((2,)*3))
                    native=f if len(f)==24 else lifted
                    r.update(properties(truth,native))
                    r.update({'projected_'+k:v for k,v in properties(truth,lifted).items()})
                r.update(time80=int(r['charged_s']<=80),dispatch80=int(r['dispatch_s']<=80))
                if g=='old':
                    pm=reference[g,name,sn,'PM','full']
                    r['speed_ratio']=pm['charged_s']/r['charged_s']
                    r['speed3']=int(r['speed_ratio']>=3)
                    r['speed5']=int(r['speed_ratio']>=5)
                    r['structure']=int(all(r[k]<=pm[k]+1e-10 for k in ('core_error','void_excess') if k in r)
                        and r.get('core_iou',1)+1.e-10>=pm.get('core_iou',1))
                    r['joint']=r['joint4']*r['speed3']*r['time80']*r['structure']
                    r['strict']=int(r['joint'] and r['rel_l2']<=pm['rel_l2'] and r['iou_30']>=pm['iou_30']
                           and r['h1_sigma']<=pm['h1_sigma'] and r['h2_sigma']<=pm['h2_sigma'])
                    r['process_joint']=int(r['joint4'] and r['structure'] and r['dispatch80'] and pm['charged_s']>=3*r['dispatch_s'])
                results.append(r)
    points={namekey(r):r for r in results}
    points.update(reference)
    for r in results:
        g,n,s,a,b=namekey(r)
        if a!='A':continue
        for arm,tag in ([(t,b) for t in plan['arms'][g] if t not in ('A','CAL')]+
                      ([('V2','fine'),('PM','full'),('Fisher','full')] if g=='old' else [])):
            ref=points[g,n,s,arm,tag]
            item=dict(group=g,target=n,snr=s,stage=b,baseline=arm)
            for k in ('rel_l2 iou_30 h1_sigma h2_sigma charged_s native_l2 native_iou target_interior_rel_l2 '
                      'background_rms core_error core_iou void_fill fit_sigma dispatch_s feature_mae').split():
                if k in r and k in ref:item[k]=r[k]-ref[k]
            item['speed']=ref['charged_s']/r['charged_s']
            item['both_waves']=int(item['h1_sigma']<0 and item['h2_sigma']<0)
            item['wins4']=int(item['rel_l2']<0 and item['iou_30']>0 and item['both_waves'])
            item['native_both']=int(item['native_l2']<0 and item['native_iou']>0)
            pieces.append(item)
    assert len(results)+len(pressure)==len(batch)*len(stages(plan)) and len(limits)==12
    for f,r in [('scores',results),('summary',summarize(results)),('paired',pieces),('pressure',pressure),('ceilings',limits)]:
        write_csv(Z/(f+'.csv'),r)
    print('scored',len(results),len(pressure),'ceilings',len(limits),datetime.now(timezone.utc).isoformat())
if __name__=='__main__':main()
