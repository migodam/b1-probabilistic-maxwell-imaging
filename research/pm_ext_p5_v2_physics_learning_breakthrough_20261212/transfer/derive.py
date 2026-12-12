"""Orthogonal decomposition of material errors, and per-output cost and amortization."""
from evaluate import *
from gallery import GROUPS

def detail(x):
    return x-np.kron(mean12(x),np.ones((2,2,2)))
def energy(x):return float(np.sum(x*x))
def decompose():
    verify()
    rows=[];pace=timer()
    for g,ns in GROUPS.items():
        for i,(name,title) in enumerate(ns):
            with np.load(truthfile(g,name)) as z:gt=z['x_fine']
            norm=energy(gt)
            for db in (70,80):
                for a in ('A','X','L','V','C'):
                    f=Y/f'results/{g}/{g}{i:02d}_{db}_{a}.npz'
                    with np.load(f) as r:
                        base=r['base_material']
                        h=r['frozen'].reshape(gt.shape)
                        for tag in ('base_material','frozen','proposal','learned','anchor','end_material'):
                            if a=='C' and tag not in ('base_material','frozen','end_material'):continue
                            v=r[tag].reshape(gt.shape)
                            e=v-gt
                            q=detail(e)
                            em=energy(e-q);ef=energy(q)
                            assert abs(em+ef-energy(e))<1e-9*norm
                            ref=detail(gt-h);delta=detail(v-h)
                            t=energy(delta)
                            dot=float(np.sum(delta*ref))
                            gain=(2*dot-t)/norm
                            assert abs(gain-(energy(ref)-ef)/norm)<1.e-10
                            rows.append(dict(group=g,target=name,snr=db,arm=a,stage=tag,energy=energy(e)/norm,
                                mean_error=em/norm,detail_error=ef/norm,detail_gain_vs_h=gain,
                                correction_energy=t/norm,dot=dot/norm,
                                detail_cosine=dot/max(1.e-30,math.sqrt(t*energy(ref))),
                                x24=math.sqrt(energy(e)/norm)))
                    pace()
    write_csv(E7/'components.csv',rows)
    agg=[]
    for g in GROUPS:
        for k in ('learned','end_material'):
            for ref in (['X','L','V'] if k=='learned' else ['X','L','V','C']):
                by=[]
                for n,_ in GROUPS[g]:
                    sub=select(rows,group=g,target=n,stage=k)
                    a,b=select(sub,arm='A'),select(sub,arm=ref)
                    assert len(a)==len(b)==2
                    by.append({j:mean(a,j)-mean(b,j) for j in ['mean_error','detail_error','energy']})
                res=dict(group=g,stage=k,ref=ref,n=len(by))
                for j in by[0]:
                    res['delta_'+j]=mean(by,j)
                    res['wins_'+j]=sum(v[j]<0 for v in by)
                agg.append(res)
    write_csv(E7/'component_effects.csv',agg)
def timing():
    verify()
    jobs=records('jobs');measures=records('scores');ref=read(E7/'cost.json')
    cpu0=list(csv.DictReader((U/'evidence/scores.csv').open()))
    reports=[];comparisons=[]
    for r in select(measures,arm='A'):
        g,n,s=r['group'],r['target'],r['snr']
        common=dict(group=g,target=n,snr=s)
        c=unique(jobs,**common,arm='A')
        job=unique(ref['assignments'],label='mainpanel' if g=='old' else 'transtest')
        q=dict(**common)
        for k in 'charged_s saved_s dispatch_s input_s weights_s bps_s seed_s prox_s coarse_s block_setup_s block_s block_lift_s native_s prior_s visible_s corrector_s pilot_s forecast_s coarse_qp_s block_qp_s coarse_jac_s block_jac_s coarse_physics_s block_physics_s native_physics_s rhs count resolution_s risk_step_s risk_endpoint_s risk_s risk risk_raw'.split():
            q[k]=float(c[k])
        charge=q['charged_s']
        q['inference_s']=sum(q[k] for k in ('weights_s','seed_s','prox_s','prior_s'))
        q['rest_after_coarse_s']=q['block_s']+q['native_s']+q['forecast_s']
        q['refine_excluding_anchor_s']=q['block_s']+q['native_s']-q['prior_s']
        q['inference_including_lift_s']=q['inference_s']+q['block_lift_s']
        q['coarse_excluding_network_s']=q['coarse_s']-q['weights_s']-q['seed_s']-q['prox_s']
        q['refine_excluding_network_setup_s']=q['refine_excluding_anchor_s']-q['block_lift_s']-q['block_setup_s']
        q['refine_solver_s']=q['refine_excluding_network_setup_s']-q['resolution_s']-q['risk_step_s']
        q['forecast_only_s']=q['forecast_s']-q['risk_endpoint_s']
        q['physics_without_network_s']=q['refine_solver_s']+q['coarse_excluding_network_s']
        assert min(q['forecast_only_s'],q['refine_solver_s'])>0.
        q['balance_check_s']=charge-sum(q[k] for k in ('inference_including_lift_s','physics_without_network_s','resolution_s','risk_s','block_setup_s','forecast_only_s','input_s'))
        q['remainder']=charge-sum(q[k] for k in ['input_s','coarse_s','block_s','native_s','forecast_s'])
        q['fixed_setup_s']=job['bps']+job['bank'];q['fixed_train_s']=ref['fixed_s']
        q['with_development_s']=ref['fixed_s']+ref['validation_s']
        q['paired_development_s']=q['with_development_s']+ref['X_s']+ref['L_s']
        same=select(measures,**common)
        for peer in ['C','X','L','V']+(['M','M40'] if g=='old' else []):
            t=unique(same,arm=peer)
            item=dict(**common,ref=peer,ref_s=float(t['charged_s']),A_s=charge)
            for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma charged_s'.split():
                item['difference_'+k]=float(r[k])-float(t[k])
            item['ratio']=item['ref_s']/charge
            comparisons.append(item)
        if g=='old':
            base=unique(same,arm='M')
            cost=float(base['charged_s'])
            historic=unique(cpu0,target=n,snr=s,stage='full',arm='PM')
            fixed=ref['fixed_s']+q['fixed_setup_s']
            q.update(M_s=cost,M_dispatch_s=float(base['dispatch_s']),historic_s=float(historic['charged_s']),
                     same_ratio=cost/charge,cold_ratio=float(base['dispatch_s'])/q['dispatch_s'],
                     historic_ratio=float(historic['charged_s'])/charge,setup_once_ratio=cost/(charge+q['fixed_setup_s']))
            for volume in (1,100,1000,10000):
                q[f'amortized_ratio_{volume}']=cost/(charge+fixed/volume)
                q[f'including_dev_{volume}']=cost/(charge+(q['fixed_setup_s']+q['with_development_s'])/volume)
                q[f'including_control_{volume}']=cost/(charge+(q['fixed_setup_s']+q['paired_development_s'])/volume)
            for target in (1,3,5):
                q[f'count_to_{target}x']=math.ceil(fixed/(cost/target-charge)) if cost/target>charge else ''
        reports.append(q)
    write_csv(E7/'runtime.csv',reports);write_csv(E7/'pairs.csv',comparisons)
    points=[];names={}
    for g,items in GROUPS.items():
        names[g]={'old':'原组','trans':'独立确认'}[g]+'六件中位数'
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
    write_csv(E7/'frontier.csv',points)
    enc=lambda q:json.dumps(q,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (D/'frontier.html').write_text((D/'frontier.template.html').read_text().replace('__NAMES__',enc(names)).replace('__POINTS__',enc(points)))
    print(len(points),'individual and aggregate Pareto comparisons')
if __name__=='__main__':decompose();timing()
