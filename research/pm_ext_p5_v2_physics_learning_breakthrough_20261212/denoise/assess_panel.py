"""Offline scoring. Run only after close_panel has sealed all forecast states."""
from seal_predictions import *
import time
def decompose(u):
    # H = neighbor mean. ker(H) = span of the alternating unit vector a.
    a=(-1.)**np.arange(24)/np.sqrt(24.)
    visible=u.copy()
    for j in (0,1,2):
        sl=np.moveaxis(visible,j,-1)
        sl-=np.sum(sl*a,axis=-1,keepdims=True)*a
    silent=u-visible
    raw=np.lib.stride_tricks.sliding_window_view(silent,(2,)*3).mean(axis=(-1,-2,-3))
    leakage=float(abs(raw).max())
    assert leakage<1.e-12
    def sq(v):return float(np.sum(v*v))
    full=sq(u)
    block=sq(mean12(u))*8.
    edge=sq(visible)-block
    alias=sq(silent)
    assert abs(full-block-edge-alias)<1.e-10*max(1.,full) and edge>=-1.e-10
    return dict(total=full,block=block,overlap=edge,alternating=alias,leakage=leakage)

def inspect_mode(ids,k,f,t,b):
    r=dict(**ids,stage=k)
    true,err,orig,delta=map(decompose,[t,f-t,b-t,f-b])
    for q,stats in [('truth',true),('error',err),('origin',orig),('change',delta)]:
        for key,v in stats.items():r[q+'_'+key]=v
    for key in ['total','block','overlap','alternating']:
        r['reduction_'+key]=(orig[key]-err[key])/true['total']
        r['fraction_'+key]=true[key]/true['total']
        r['shift_'+key]=delta[key]/max(1.e-25,delta['total'])
        r['ratio_'+key]=np.sqrt(err[key]/max(1.e-25,true[key]))
    return r

def detailed(r,f,x,t):
    for title,mask in [('inside',t>0.),('empty',t==0.),('foreground',t>=.30)]:
        ref=t[mask];est=f[mask]
        r['fine_n_'+title]=len(est)
        r['fine_rmse_'+title]=np.sqrt(np.mean((est-ref)**2)) if len(est) else np.nan
        if title!='empty':r['fine_rel_'+title]=rel(est,ref)
    r['fine4']=int(r['native_l2']<=.30 and r['native_iou']>=.70 and r['waves'])
    r['fine_saturation']=int(float(f.max())>=5.49)
    r['alert']=int(r['fit_sigma']>2.5 or float(x.max())>=5.49)
    r['time80']=int(r['charged_s']<=80)
    r['dispatch80']=int(r['dispatch_s']<=80)
    r['worse_wave']=max(r['h1_sigma']/9,r['h2_sigma']/12)
    r['fine_joint80']=r['time80']*r['fine4']

def comparisons(results,ref):
    key=lambda r:(r['group'],r['target'],int(r['snr']),r['arm'],r['stage'])
    points={key(r):r for r in results}
    assert len(results)==len(points)
    points.update(ref)
    pieces=[]
    for r in results:
        g,n,s,a,b=key(r)
        if (a,b)!=('A','U'):continue
        base=[('A','base'),('C','U'),('C','base'),('A','I'),('A','L'),('A','G'),('A','coarse')]
        if g!='shift':base+=[('R3','U')]
        if g=='old':base+=[('RAW','U'),('V2','fine'),('PM','full'),('Fisher','full')]
        for arm,tag in base:
            q=points[g,n,s,arm,tag]
            item=dict(group=g,target=n,snr=s,baseline=arm+'_'+tag)
            for k in ('rel_l2 iou_30 h1_sigma h2_sigma charged_s native_l2 native_iou target_interior_rel_l2 '
                      'background_rms core_error core_iou void_fill fit_sigma dispatch_s feature_mae '
                      'fine_rmse_empty fine_rel_inside native_volume').split():
                if k in r and k in q:item[k]=r[k]-q[k]
            item['speed']=q['charged_s']/r['charged_s']
            item['worse_wave']=r['worse_wave']-max(q['h1_sigma']/9,q['h2_sigma']/12)
            item['both_waves']=int(item['h1_sigma']<0 and item['h2_sigma']<0)
            item['wins4']=int(item['rel_l2']<0 and item['iou_30']>0 and item['both_waves'])
            item['native_both']=int(item['native_l2']<0 and item['native_iou']>0)
            item['native_all']=item['native_both']*item['both_waves']
            pieces.append(item)
    return pieces

def main():
    batch,plan=verify()
    parent=read(E4/"parent_seal.json")
    assert parent["complete"] and parent["checkpoints"]==24 and parent["jobs"]==12
    from offline import score,ceiling,getcsv
    from dev import assess,metrics
    from grade import properties,summarize
    results=[];pressure=[];limits=[];reference={};modes=[]
    for r in getcsv(E/'scores.csv'):
        if (r['arm'],r['stage']) not in (('A','fine'),('PM','full'),('Fisher','full')):continue
        r.update(group='old')
        if r['arm']=='A':r.update(arm='V2')
        reference['old',r['target'],int(r['snr']),r['arm'],r['stage']]={k:(float(v) if k not in
            ('arm','target','device','hardware','stage','group','alert') else v) for k,v in r.items() if v!=''}
    for rr in getcsv(U/'native/evidence/scores.csv'):
        if rr['arm']!='A' or rr['stage']!='U':continue
        anchor={}
        for k,v in rr.items():
            if v=='' or k not in ('rel_l2','iou_30','h1_sigma','h2_sigma','charged_s','native_l2','native_iou','target_interior_rel_l2',
                'background_rms','core_error','core_iou','void_fill','fit_sigma','dispatch_s','feature_mae','fine_rmse_empty',
                'fine_rel_inside','native_volume'):continue
            anchor[k]=float(v)
        reference[rr['group'],rr['target'],int(rr['snr']),'R3','U']=anchor
    start,active=time.perf_counter(),time.process_time()
    for ids,p in batch:
        nap=(time.process_time()-active)/.27-(time.perf_counter()-start)
        if nap>.03:time.sleep(nap)
        g=ids['group'];name=ids['target'];sn=ids['snr'];a=ids['arm']
        log=read(p.with_suffix('.json'))
        if g=='stress':
            with np.load(J/'data/ood'/f"{ids['idx']:04d}.npz") as truth,np.load(p) as f:
                for tag in utilities(ids,plan):
                    mat=f[tag+'_material'];x=f[tag+'_x']
                    m=metrics(mat,{w:f[tag+'_'+w] for w in ('h1','h2')},truth)
                    co=assess(x,truth);budget=costs(log,tag)
                    pressure.append(dict(**ids,stage=tag,family=str(truth['family']),**budget,
                        **m,coarse_iou=co['iou'],peak_x=float(x.max()),peak_fine=float(mat.max()),
                        peak_gt=float(truth['x24'].max()),waves=int(m['h1']<=9 and m['h2']<=12),
                        fine_saturation=int(mat.max()>=5.49),alert=int(budget['fit_sigma']>2.5 or x.max()>=5.49)))
            continue
        vault={'old':SRC,'new':J/'confirmation','offset':J/'offset_panel','shift':J/'shift_panel'}[g]/'vault'/(name+'.npz')
        with np.load(vault,allow_pickle=False) as truth,np.load(p) as arr:
            t=truth['x_fine']
            if sn==70 and a=='A':limits.append(dict(group=g,**ceiling(name,t)))
            b=arr['base_material']
            for tag in utilities(ids,plan):
                x,f,b1,b2=(arr[tag+'_'+key] for key in ('x','material','h1','h2'))
                r=score(name,sn,a,tag,truth,x,f,b1,b2,dict(group=g,**costs(log,tag)))
                lifted=np.kron(x,np.ones((2,)*3))
                native=f if len(f)==24 else lifted
                if g!='old':
                    r.update(properties(truth,native))
                    r.update({'projected_'+k:v for k,v in properties(truth,lifted).items()})
                detailed(r,native,x,t)
                mode=inspect_mode(ids,tag,native,t,b)
                assert abs(mode['ratio_total']-r['native_l2'])<1.e-10 and abs(mode['ratio_block']-r['rel_l2'])<1.e-9
                modes.append(mode)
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
                    r['fine_joint']=r['fine_joint80']*r['speed3']*r['structure']
                results.append(r)
    assert len(results)==504 and len(pressure)==15 and len(limits)==24
    pieces=comparisons(results,reference)
    summary=summarize(results)
    for row in summary:
        group=[r for r in results if all(row[k]==r[k] for k in ('group','snr','arm','stage'))]
        for k in ['fine4','fine_saturation','fine_joint80','fine_joint']:
            if k in group[0]:row[k]=sum(r[k] for r in group)
        for k in ['worse_wave','fine_rmse_empty','fine_rel_inside','block_s','native_s','dual_s','prior_s','calibration_s','primary_with_diagnostics_s']:
            row[k]=np.nanmedian([r[k] for r in group])
    for f,r in [('scores',results),('summary',summary),('paired',pieces),('modes',modes),('pressure',pressure),('ceilings',limits)]:
        write_csv(E4/(f+'.csv'),r)
    print('scored',len(results),len(pressure),'ceilings',len(limits),now(),flush=True)
if __name__=='__main__':main()
