"""Read the sealed test data only after closure of all 125+12 fits."""
from seal_batch import *
from itertools import groupby
import math
def records(k):return list(csv.DictReader((E7/(k+'.csv')).open()))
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
    assert group in ('old','moment')
    return (SRC if group=='old' else J/'moment_panel')/'vault'/(n+'.npz')
def estimates(group,n,db,arm):
    lock=read(E7/'lock.json')
    if arm in ('M','M40'):
        path=P/f'{n}_{db}'/'predictions'/f'{n}_{db}_{MTH}.npz'
        with np.load(path) as p:
            i=int(arm=='M')
            x=p['x'][i];v=np.kron(x,np.ones((2,2,2)))
            return x,v,p['h1'][i],p['h2'][i]
    key=n if group!='old' else f'old{TARGETS.index(n):02d}'
    directory=Y/'results'/group
    path=directory/f"{key}_{db}_{arm.split('_')[-1]}.npz"
    with np.load(path) as p:return tuple(p['end_'+k] for k in ('x','material','h1','h2'))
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
    if name.startswith('moment'):
        roi=z['roi_mask']
        mask=z['air_mask'] if z['air_mask'].any() else z['core_mask']
        assert mask.any()
        r.update(feature_n=int(mask.sum()),feature_volume=float(z['roi_fraction'].sum()),
             feature_mae=float(abs(m[mask]-true[mask]).mean()),feature_mean=float(m[mask].mean()),
             feature_bias=float(np.mean(m[mask]-true[mask])),main_mean=float(true[mask].mean()),
             broad_mae=float(abs(m[roi]-true[roi]).mean()))
        if z['air_mask'].any():
            assert not true[mask].any()
            r.update(air_n=int(mask.sum()),air_fill=int((m[mask]>=.3).sum()),air_rate=float((m[mask]>=.3).mean()))
        else:
            r.update(core_mean=float(m[mask].mean()),core_truth=float(true[mask].mean()),
                     core_error=float(abs(m[mask].mean()-true[mask].mean())))
    if name=='eccentric_core_shell' or name.startswith('moment') and not z['air_mask'].any():
        truth_high=true>=3.9;high=m>=3.9
        r['symmetric_core_iou']=float((high&truth_high).sum()/max(1,(high|truth_high).sum()))

def paired_cost():
    training=read(Y/'learn/training.json')
    rows=records('trajectories')
    assert len(rows)==200
    fixed=read(U/'denoise/evidence/account.json')['fixed_s']
    info=dict(inherited=fixed,V_fixed_s=read(U/'trajectory/evidence/cost.json')['fixed_s'],samples=200,inputs=sum(float(r['elapsed_s']) for r in rows),
              common_s=training['setup_s'],A_s=training['full']['wall_s'],X_s=training['blind']['wall_s'],
              training_both_s=training['total_s'],validation_s=0.,precompute_s=0.,assignments=[])
    for label in ('leftfit','rightfit','develop','mainpanel','momenttest','pressure'):
        lines=(Y/'logs'/(label+'.log')).read_text().splitlines()
        a=dict(label=label,hardware='NVIDIA L4' if label in ('rightfit','mainpanel') else 'Tesla T4',
            bps=float(next(l.split()[1] for l in lines if l.startswith('BPS_precompute_s '))),
            bank=float(next(l.split()[1] for l in lines if l.startswith('bank_wall_s '))))
        if label in ('leftfit','rightfit'):
            a['cpu_or_gpu_wall_s']=sum(float(z.split()[2]) for z in lines if z.startswith('closed '))
            info['precompute_s']+=a['bps']+a['bank']
        else:
            a['cpu_or_gpu_wall_s']=sum(float(z.split()[-1]) for z in lines if z.startswith('closed '))
            if label=='develop':info['validation_s']=a['cpu_or_gpu_wall_s']+a['bps']+a['bank']
        info['assignments'].append(a)
    info['fixed_s']=fixed+info['precompute_s']+info['inputs']+info['common_s']+info['A_s']
    info['fixed_X_s']=info['fixed_s']-info['A_s']+info['X_s']
    write_json(E7/'cost.json',info)
    return info
def cluster(rows):
    out=[]
    for g,arms in [('old',['M','M40','C','X','V']),('moment',['C','X','V'])]:
        for n in sorted({r['target'] for r in rows if r['group']==g}):
            for a in arms:
                ours=select(rows,group=g,target=n,arm='A');other=select(rows,group=g,target=n,arm=a)
                assert len(ours)==len(other)==2
                item=dict(group=g,target=n,ref=a)
                for k in ('rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma fit_sigma charged_s dispatch_s worst waves joint4 fine4 interior_l2_24 background_rms_24'+(' feature_mae broad_mae' if g=='moment' else '')).split():
                    item['diff_'+k]=mean(ours,k)-mean(other,k)
                item.update(both_db=int(all(r['waves'] for r in ours)),ref_both_db=int(all(r['waves'] for r in other)))
                item.update(beat_both=int(item['diff_h1_sigma']<0 and item['diff_h2_sigma']<0))
                item['beat_fine_all']=int(item['diff_native_l2']<0 and item['diff_native_iou']>0 and item['beat_both'])
                item['faster']=int(item['diff_charged_s']<0)
                item['both_all']=int(all((lambda u,v:u['native_l2']<v['native_l2'] and u['native_iou']>=v['native_iou']
                    and u['h1_sigma']<v['h1_sigma'] and u['h2_sigma']<v['h2_sigma'])(
                        unique(ours,snr=s),unique(other,snr=s)) for s in (70,80)))
                out.append(item)
    write_csv(E7/'by_material.csv',out)
    effects=[]
    for g,arm in sorted(set((q['group'],q['ref']) for q in out)):
        a=select(out,group=g,ref=arm)
        v=dict(group=g,ref=arm,n=len(a))
        for k in a[0]:
            if k.startswith('diff_'):v[k]=mean(a,k)
        for k in ('faster','beat_both','beat_fine_all','both_all','both_db','ref_both_db'):v[k]=sum(q[k] for q in a)
        v['net']=int(v['diff_h1_sigma']<0 and v['diff_h2_sigma']<0 and v['diff_native_l2']<0 and v['diff_native_iou']>0 and v['both_db']>=v['ref_both_db'])
        for k in ('charged_s','dispatch_s'):
            v['median_diff_'+k]=med(a,'diff_'+k)
        v['quality_and_time']=int(v['net'] and v['median_diff_charged_s']<0 and v['median_diff_dispatch_s']<0)
        effects.append(v)
    write_csv(E7/'effects.csv',effects)
def summary(rows):
    data=[]
    for g,arm,s in sorted(set((r['group'],r['arm'],r['snr']) for r in rows)):
        a=select(rows,group=g,arm=arm,snr=s)
        assert len(a)==6
        v=dict(group=g,arm=arm,snr=s,n=len(a))
        for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma fit_sigma charged_s dispatch_s worst interior_l2_24 background_rms_24 speed speed_cold speed_with_1000 visits_s'.split():
            if k in a[0]:v[k]=med(a,k)
        for k in 'imaging waves joint4 fine4 alert silent_miss closer beats4 structure speed3 speed5 strict strict_cold strict_both strict_fine'.split():
            if k in a[0]:v[k]=sum(r[k] for r in a)
        data.append(v)
    write_csv(E7/'summary.csv',data)
def run():
    l,batch=verify()
    from ambiguity import main as enclose_predictions
    enclose_predictions()
    from offline import score,ceiling
    from dev import metrics,assess
    costs=records('jobs');parent=records('parent_cost')
    rows=[];stress=[];bounds=[];pace=timer()
    for pot in ('old','moment'):
        members=list(TARGETS) if pot=='old' else [f'moment{i:02d}' for i in range(6)]
        arms=['M','M40','C','X','V','A','CAL','RAW'] if pot=='old' else ['C','X','V','A']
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
                            q=unique(costs,target=n,snr=db,arm=arm.split('_')[-1])
                        clockinfo={k:float(q[k]) for k in ('charged_s','dispatch_s','fit_sigma','pde')}
                        clockinfo['group']=pot
                        rec=score(n,db,arm,'fast' if arm=='M40' else 'full',z,x,mat,h1,h2,clockinfo)
                        adjust(rec,z,mat)
                        rows.append(rec)
    for ids,f in batch:
        if ids['group']!='stress':continue
        pace()
        with np.load(J/'data/ood'/f"{ids['idx']:04}.npz") as z,np.load(f) as p:
            tag='end'
            m=p[tag+'_material'];x=p[tag+'_x']
            q=unique(costs,task=ids['task'])
            h=metrics(m,{k:p[tag+'_'+k] for k in ('h1','h2')},z)
            r=dict(**ids,family=str(z['family']),**h,gt=float(z['x24'].max()),peak=float(x.max()),peak24=float(m.max()),
                fit_sigma=float(q['fit_sigma']),charged_s=float(q['charged_s']),waves=int(h['h1']<=9 and h['h2']<=12))
            r['alert']=int(r['peak']>=5.49 or r['fit_sigma']>2.5)
            stress.append(r)
    cost=paired_cost()
    for r in rows:
        fixed=cost['fixed_X_s'] if r['arm']=='X' else cost['V_fixed_s'] if r['arm']=='V' else cost['fixed_s']
        if r['group']!='old':continue
        base=unique(rows,target=r['target'],snr=r['snr'],arm='M')
        s=r['speed']=base['charged_s']/r['charged_s']
        r['speed_cold']=base['dispatch_s']/r['dispatch_s']
        r['speed_with_1000']=base['charged_s']/(r['charged_s']+(fixed/1000. if r['arm'] in ['A','CAL','RAW','X','V'] else 0.))
        r['time80']=int(r['charged_s']<=80)
        r['speed3']=int(s>=3);r['speed5']=int(s>=5)
        r['structure']=int(all(r[k]<=base[k]+1.e-10 for k in ['core_error','void_excess'] if k in base)
                           and r.get('core_iou',1)+1.e-10>=base.get('core_iou',1))
        r['strict']=r['speed3']*r['joint4']*r['time80']*r['structure']
        r['strict_cold']=int(r['dispatch_s']<=80 and r['speed_cold']>=3)*r['joint4']*r['structure']
        r['strict_both']=r['strict']*r['strict_cold']
        r['strict_fine']=r['speed3']*r['fine4']*r['time80']*r['structure']
        r['beats4']=int(r['rel_l2']<base['rel_l2'] and r['iou_30']>base['iou_30'] and
                        r['h1_sigma']<base['h1_sigma'] and r['h2_sigma']<base['h2_sigma'])
    assert len(rows)==144 and len(stress)==5
    write_csv(E7/'scores.csv',rows);write_csv(E7/'pressure.csv',stress);write_csv(E7/'ceilings.csv',bounds)
    cluster(rows);summary(rows)
    print('scored',len(rows),len(stress),flush=True)
if __name__=='__main__':run()
