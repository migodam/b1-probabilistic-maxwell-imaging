"""Read the sealed test data only after closure of all 137+12 fits."""
from seal_batch import *
from itertools import groupby
import math
def records(k):return list(csv.DictReader((E6/(k+'.csv')).open()))
def columns(r,keys):return {k:r[k] for k in keys.split()}
def select(rows,**kw):
    return [r for r in rows if all(str(r.get(k))==str(v) for k,v in kw.items())]
def unique(rows,**kw):
    z=select(rows,**kw);assert len(z)==1,kw
    return z[0]
def mean(rows,k):return float(np.mean([float(r[k]) for r in rows]))
def med(rows,k):return float(np.median([float(r[k]) for r in rows]))
def timer():
    a,b=clock(),cpu()
    def pace():
        w=(cpu()-b)/.25-(clock()-a)
        if w>.035:time.sleep(w)
    return pace
def truthfile(group,n):
    assert group in ('old','seam')
    return (SRC if group=='old' else J/'seam_panel')/'vault'/(n+'.npz')
def estimates(group,n,db,arm):
    lock=read(E6/'lock.json')
    if arm in ('M','M40'):
        path=P/f'{n}_{db}'/'predictions'/f'{n}_{db}_{MTH}.npz'
        with np.load(path) as p:
            i=int(arm=='M')
            x=p['x'][i];v=np.kron(x,np.ones((2,2,2)))
            return x,v,p['h1'][i],p['h2'][i]
    key=n if group!='old' else f'old{TARGETS.index(n):02d}'
    directory=Y/'atomic' if arm.startswith('R_') else Y/'results'/group
    path=directory/f"{key}_{db}_{arm.split('_')[-1]}.npz"
    with np.load(path) as p:return tuple(p['u'+str(lock['step'])+'_'+k] for k in ('x','material','h1','h2'))
def adjust(r,z,m):
    name=r['target'];true=z['x_fine']
    fg=true>=.3;air=true==0.
    r['fine4']=int(r['native_l2']<=.30 and r['native_iou']>=.70 and r['waves'])
    r['interior_l2_24']=rel(m[fg],true[fg])
    r['background_rms_24']=float(np.sqrt(np.mean(m[air]**2)))
    r['volume_cells_24']=int((m>=.3).sum());r['true_cells_24']=int(fg.sum())
    r['worst']=max(r['h1_sigma']/9,r['h2_sigma']/12)
    r['alert']=int(r['fit_sigma']>2.5 or r['decision_peak']>=5.49)
    r['silent_miss']=int(not r['alert'] and not r['waves'])
    if name=='hollow_cube':
        from acquire import rotate_z
        g=(np.arange(24)+.5-12)*1.25/24
        v=np.stack(np.meshgrid(g,g,g,indexing='ij'),axis=-1)
        roi=(abs(rotate_z(v-[-.013,.021,-.017],.17))<[.245,.240,.263]).all(axis=-1)&air
        r.update(air_n=int(roi.sum()),air_fill=int((m[roi]>=.3).sum()),air_rate=float((m[roi]>=.3).mean()))
        assert roi.sum()==800
    if name.startswith('seam'):
        mask=z['roi_mask'].astype(bool);cf=z['cf_x_fine'];dx=z['delta_x']
        assert np.allclose(dx,true-cf,atol=1.e-13) and np.all((dx!=0)==mask)
        norm=np.linalg.norm(dx[mask])
        factor=float(np.sum(dx[mask]*(m[mask]-cf[mask]))/(norm**2))
        dist_main=np.linalg.norm(m[mask]-true[mask])/norm
        dist_cf=np.linalg.norm(m[mask]-cf[mask])/norm
        assert abs(dist_cf**2-dist_main**2-(2*factor-1))<1.e-9
        r.update(coefficient=factor,closer=int(factor>.5),distance_main=dist_main,distance_alt=dist_cf,
          feature_n=int(mask.sum()),feature_volume=float(z['roi_fraction'].sum()),feature_mae=float(abs(m[mask]-true[mask]).mean()),
          feature_mean=float(m[mask].mean()),main_mean=float(true[mask].mean()),alt_mean=float(cf[mask].mean()))
def cluster(rows):
    out=[]
    for g,arms in [('old',['M','M40','C','X']),('seam',['C','X'])]:
        for n in sorted({r['target'] for r in rows if r['group']==g}):
            for a in arms:
                ours=select(rows,group=g,target=n,arm='A');other=select(rows,group=g,target=n,arm=a)
                assert len(ours)==len(other)==2
                item=dict(group=g,target=n,ref=a)
                for k in ('rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma fit_sigma charged_s worst waves joint4 fine4 interior_l2_24 background_rms_24'+(' feature_mae coefficient closer' if g=='seam' else '')).split():
                    item['diff_'+k]=mean(ours,k)-mean(other,k)
                item.update(both_db=int(all(r['waves'] for r in ours)),ref_both_db=int(all(r['waves'] for r in other)))
                item.update(beat_both=int(item['diff_h1_sigma']<0 and item['diff_h2_sigma']<0))
                item['beat_fine_all']=int(item['diff_native_l2']<0 and item['diff_native_iou']>0 and item['beat_both'])
                item['faster']=int(item['diff_charged_s']<0)
                out.append(item)
    write_csv(E6/'by_material.csv',out)
    effects=[]
    for g,arm in sorted(set((q['group'],q['ref']) for q in out)):
        a=select(out,group=g,ref=arm)
        v=dict(group=g,ref=arm,n=len(a))
        for k in a[0]:
            if k.startswith('diff_'):v[k]=mean(a,k)
        for k in ('faster','beat_both','beat_fine_all','both_db','ref_both_db'):v[k]=sum(q[k] for q in a)
        v['net']=int(v['diff_h1_sigma']<0 and v['diff_h2_sigma']<0 and v['diff_native_l2']<0 and v['diff_native_iou']>0 and v['both_db']>=v['ref_both_db'])
        effects.append(v)
    write_csv(E6/'effects.csv',effects)
def summary(rows):
    data=[]
    for g,arm,s in sorted(set((r['group'],r['arm'],r['snr']) for r in rows)):
        a=select(rows,group=g,arm=arm,snr=s)
        assert len(a)==6
        v=dict(group=g,arm=arm,snr=s,n=len(a))
        for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma fit_sigma charged_s dispatch_s worst interior_l2_24 background_rms_24 speed speed_cold speed_with_1000 visits_s'.split():
            if k in a[0]:v[k]=med(a,k)
        for k in 'imaging waves joint4 fine4 alert silent_miss closer beats4 structure speed3 speed5 strict strict_fine'.split():
            if k in a[0]:v[k]=sum(r[k] for r in a)
        data.append(v)
    write_csv(E6/'summary.csv',data)
def run():
    l,batch=verify()
    assert read(E6/'seal.json')['atomic_jobs']==36
    mark=read(E6/'witness_seal.json')
    assert mark['complete'] and mark['count']==24
    from offline import score,ceiling
    from dev import metrics,assess
    costs=records('jobs');parent=records('parent_cost');alt=records('atomic_jobs')
    rows=[];stress=[];bounds=[];pace=timer()
    for pot in ('old','seam'):
        members=list(TARGETS) if pot=='old' else [f'seam{i:02d}' for i in range(6)]
        arms=['M','M40','C','X','A','CAL','RAW'] if pot=='old' else ['C','X','A','R_C','R_X','R_A']
        for n in members:
            with np.load(truthfile(pot,n),allow_pickle=False) as z:
                bounds.append(dict(group=pot,**ceiling(n,z['x_fine'])))
                for db in (70,80):
                    for arm in arms:
                        pace()
                        x,mat,h1,h2=estimates(pot,n,db,arm)
                        if arm in ('M','M40'):
                            q=unique(parent,target=n,snr=db,stage='full' if arm=='M' else 'fast')
                        else:
                            q=unique(alt if arm.startswith('R_') else costs,target=n,snr=db,arm=arm.split('_')[-1])
                        clockinfo={k:float(q[k]) for k in ('charged_s','dispatch_s','fit_sigma','pde')}
                        clockinfo['group']=pot
                        rec=score(n,db,arm,'fast' if arm=='M40' else 'full',z,x,mat,h1,h2,clockinfo)
                        adjust(rec,z,mat)
                        rows.append(rec)
    for ids,f in batch:
        if ids['group']!='stress':continue
        pace()
        with np.load(J/'data/ood'/f"{ids['idx']:04}.npz") as z,np.load(f) as p:
            tag='u'+str(l['step'])
            m=p[tag+'_material'];x=p[tag+'_x']
            q=unique(costs,task=ids['task'])
            h=metrics(m,{k:p[tag+'_'+k] for k in ('h1','h2')},z)
            r=dict(**ids,family=str(z['family']),**h,gt=float(z['x24'].max()),peak=float(x.max()),peak24=float(m.max()),
                fit_sigma=float(q['fit_sigma']),charged_s=float(q['charged_s']),waves=int(h['h1']<=9 and h['h2']<=12))
            r['alert']=int(r['peak']>=5.49 or r['fit_sigma']>2.5)
            stress.append(r)
    fixed=read(U/'denoise/evidence/account.json')['fixed_s']
    for r in rows:
        if r['group']!='old':continue
        base=unique(rows,target=r['target'],snr=r['snr'],arm='M')
        s=r['speed']=base['charged_s']/r['charged_s']
        r['speed_cold']=base['dispatch_s']/r['dispatch_s']
        r['speed_with_1000']=base['charged_s']/(r['charged_s']+(fixed/1000. if r['arm'] in ['A','CAL','RAW','X'] else 0.))
        r['time80']=int(r['charged_s']<=80)
        r['speed3']=int(s>=3);r['speed5']=int(s>=5)
        r['structure']=int(all(r[k]<=base[k]+1.e-10 for k in ['core_error','void_excess'] if k in base)
                           and r.get('core_iou',1)+1.e-10>=base.get('core_iou',1))
        r['strict']=r['speed3']*r['joint4']*r['time80']*r['structure']
        r['strict_fine']=r['speed3']*r['fine4']*r['time80']*r['structure']
        r['beats4']=int(r['rel_l2']<base['rel_l2'] and r['iou_30']>base['iou_30'] and
                        r['h1_sigma']<base['h1_sigma'] and r['h2_sigma']<base['h2_sigma'])
    assert len(rows)==156 and len(stress)==5
    write_csv(E6/'scores.csv',rows);write_csv(E6/'pressure.csv',stress);write_csv(E6/'ceilings.csv',bounds)
    cluster(rows);summary(rows)
    print('scored',len(rows),len(stress),flush=True)
if __name__=='__main__':run()
