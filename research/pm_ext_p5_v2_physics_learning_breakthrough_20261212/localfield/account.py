"""Machine, path, cold process, amortized and paired comparisons."""
from evaluate import *
from gallery import GROUPS
def main():
    verify()
    jobs=records('jobs')
    measures=records('scores')
    orig=list(csv.DictReader((U/'denoise/evidence/scores.csv').open()))
    cpu0=list(csv.DictReader((U/'evidence/scores.csv').open()))
    ref=read(U/'denoise/evidence/account.json')
    timing=[];comparison=[];assignments=[];deviations=[]
    for group,file in [('old','mainpanel'),('seam','seamfixed'),('stress','stresscase'),('atomic','seamtest')]:
        log=(Y/f'logs/{file}.log').read_text().splitlines()
        def value(text):return float(next(q for q in log if q.startswith(text+' ')).split()[1])
        v=dict(group=group,bps_s=value('BPS_precompute_s'),bank_s=value('bank_wall_s'))
        v.update(hardware='L4' if group=='old' else 'T4',
             cold_s=sum(float(q.split()[-1]) for q in log if q.startswith('closed ')),
             jobs=sum(q.startswith('closed ') for q in log))
        assignments.append(v)
    for file,kind,n in [('fielddev','development',7),('parent','long',12),('dropold','probe-disclosed',12),('dropseam','probe-fresh',12)]:
        log=(Y/f'logs/{file}.log').read_text().splitlines()
        lines=[q for q in log if q.startswith('closed ')]
        assert len(lines)==n
        hw=read(next((Y/'audits').glob('*.json')))['device']['hardware'] if 'drop' in file else ('T4' if file=='fielddev' else 'L4')
        assignments.append(dict(group=kind,hardware=hw,bps_s=next((float(q.split()[1]) for q in log if q.startswith('BPS_precompute_s ')),0.),
               bank_s=0.,cold_s=sum(float(q.split()[-1]) for q in lines),jobs=n))
    for r in measures:
        if r['arm']!='A':continue
        g=r['group'];n=r['target'];s=r['snr']
        co=unique(jobs,group=g,target=n,snr=s,arm='A');up=unique(assignments,group=g)
        ref4=unique(orig,group='old',target=n,snr=s,arm='A',stage='U') if g=='old' else None
        common=dict(group=g,target=n,snr=s)
        q=dict(**common)
        charge=float(co['charged_s'])
        for k in 'charged_s dispatch_s input_s weights_s bps_s seed_s prox_s coarse_s block_setup_s block_s block_lift_s native_s prior_s forecast_s coarse_qp_s block_qp_s coarse_jac_s block_jac_s coarse_physics_s block_physics_s native_physics_s rhs'.split():
            q[k]=float(co[k])
        q['remainder']=charge-sum(q[k] for k in ['input_s','coarse_s','block_s','native_s','forecast_s'])
        assert abs(q['remainder'])<.10,q
        q['additional_s']=q['block_s']+q['native_s']+q['forecast_s']
        q['train_and_gen_s']=ref['fixed_s']
        q['fixed_setup_s']=up['bps_s']+up['bank_s']
        q['single_without_training']=charge+q['fixed_setup_s']
        same=select(measures,**common)
        for peer in ['C','X']+(['M','M40'] if g=='old' else []):
            t=unique(same,arm=peer)
            item=dict(**common,ref=peer,ref_s=float(t['charged_s']),A_s=charge)
            for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma charged_s'.split():
                item['difference_'+k]=float(r[k])-float(t[k])
            item.update(ratio=item['ref_s']/charge)
            comparison.append(item)
        if ref4:
            base=unique(same,arm='M')
            historic=unique(cpu0,target=n,snr=s,stage='full',arm='PM')
            cost=float(base['charged_s'])
            fixed=ref['fixed_s']+q['fixed_setup_s']
            q.update(M_s=cost,M_dispatch_s=float(base['dispatch_s']),fourth_s=float(ref4['charged_s']),
                     historic_s=float(historic['charged_s']),same_ratio=cost/charge,fourth_ratio=float(ref4['charged_s'])/charge,
                     cold_ratio=float(base['dispatch_s'])/float(co['dispatch_s']),historic_ratio=float(historic['charged_s'])/charge,
                     setup_once_ratio=cost/q['single_without_training'])
            for volume in [1,100,1000]:q[f'amortized_ratio_{volume}']=cost/(charge+fixed/volume)
            q['count_to_3x']=math.ceil(fixed/(cost/3.-charge)) if cost/3.>charge else ''
            b4=unique(list(csv.DictReader((U/'denoise/evidence/jobs.csv').open())),**common,arm='A')
            u=dict(**common)
            for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma charged_s'.split():
                u['new_'+k]=float(r[k]);u['old_'+k]=float(ref4[k]);u['delta_'+k]=float(r[k])-float(ref4[k])
            u['dispatch_before']=float(b4['dispatch_s']);u['dispatch_now']=float(co['dispatch_s'])
            deviations.append(u)
        timing.append(q)
    write_csv(E6/'runtime.csv',timing);write_csv(E6/'pairs.csv',comparison);write_csv(E6/'sessions.csv',assignments)
    write_csv(E6/'previous.csv',deviations)
    m=read(U/'denoise/evidence/account.json')
    write_json(E6/'offline.json',dict(training_objects=200,validation_objects=25,source='../denoise/evidence/account.json',
        inherited_primary_s=m['fixed_s'],inherited_initial_generation_s=m['offline_waves_trainval_s'],
        new_training_s=0,measured_sessions=assignments))
    points=[];names={}
    for g,items in GROUPS.items():
        names[g]={'old':'原组','seam':'独立确认'}[g]+'六件中位数'
        names.update(dict(items))
        for n in [g]+[k for k,_ in items]:
            for db in (70,80):
                data=select(measures,group=g,snr=db)
                if n!=g:data=select(data,target=n)
                for a in sorted({r['arm'] for r in data}):
                    subset=select(data,arm=a)
                    item=dict(n=n,s=db,t='U' if a=='A' else a,a=a,N=len(subset),count=sum(int(v['joint4']) for v in subset),
                                count_fine=sum(int(v['fine4']) for v in subset),hw='L4' if g=='old' else 'T4')
                    for k in 'charged_s rel_l2 native_l2 iou_30 native_iou h1_sigma h2_sigma'.split():item[k]=med(subset,k)
                    points.append(item)
    write_csv(E6/'frontier.csv',points)
    enc=lambda q:json.dumps(q,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (D/'frontier.html').write_text((D/'frontier.template.html').read_text().replace('__NAMES__',enc(names)).replace('__POINTS__',enc(points)))
    print(len(points),'individual and aggregate Pareto comparisons')
if __name__=='__main__':main()
