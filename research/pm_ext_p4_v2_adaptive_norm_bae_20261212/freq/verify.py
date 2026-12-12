"""Independent score and null-equivalence checks. Optional parent comparisons."""
from settings import ROOT,WORK,RESULTS,P8,np,csv,json,table

def run():
    labels=json.loads((WORK/'vault'/'labels.json').read_text())
    receipt=json.loads((WORK/'closed.json').read_text())
    with (RESULTS/'paired.csv').open() as f:
        rows={(r['id'],r['method']):r for r in csv.DictReader(f)}
    assert len(rows)==receipt['closed']==1080
    with (RESULTS/'detection.csv').open() as f:
        decisions={r['id']:r for r in csv.DictReader(f)}
    checks=[];diffs=[];old=[];orders=[]
    for r in labels:
        key=r['id']
        with np.load(WORK/'vault'/f"{r['object']}.npz") as z:
            q,b,x=(z[k] for k in ('q','bg','x'))
        ratio=lambda a,b:np.sqrt((abs(a)**2).sum(axis=(-2,-1))/(abs(b)**2).sum(axis=(-2,-1)))*100
        with np.load(WORK/'pred'/(key+'.npz')) as estimate:
            for name in receipt['methods']:
                data=rows[key,name]
                qrel=ratio(estimate[name+'_q']-q,q-b)
                xrel=ratio(estimate[name+'_X']-x,x)
                for field,value in [('q_peak',qrel.max()),('x_peak',xrel.max()),('q_mse',np.mean(qrel**2)),
                                    ('x_mse',np.mean(xrel**2)),*[(f'x{i+1}',e.max()) for i,e in enumerate(xrel)]]:
                    diff=abs(value-float(data[field]))/max(1.,abs(value))
                    diffs.append(diff)
                    assert diff<1e-11,(key,name,field,diff)
                assert int(data['q_pass'])==int(qrel.max()<5.)
            if decisions[key]['prediction']=='clean':
                for k in ['q','X']:
                    delta=float(np.max(np.abs(estimate['adaptive_'+k]-estimate['fixedVF_'+k])))
                    assert delta==0.
                    checks.append(delta)
            if r['condition'].startswith('gauss'):
                s=ROOT/'.artifacts'/P8.name
                if r['repeat']==0:
                    path=s/'a'/'scores'/(r['source']+'.npz')
                    fields=['third_arm_local_gls_q','third_arm_adaptive_pr_q']
                else:
                    path=s/'repeat'/'predictions'/(r['source']+'.npz')
                    fields=['local','adaptive']
                if path.is_file():
                    with np.load(path) as prior:
                        d0=abs(estimate['GLS_q']-prior[fields[0]]).max()
                        d1=abs(estimate['fixedVF_q']-prior[fields[1]]).max()
                        peak=ratio(prior[fields[1]]-q,q-b).max()
                        old.append(dict(object=r['object'],condition=r['condition'],GLS_abs_max=d0,
                             vf_abs_max=d1,p8_q_peak=peak,control_q_peak=rows[key,'fixedVF']['q_peak'],
                             source=r['source'],id=key,control_order=rows[key,'fixedVF']['vf_order']))
                    meta=path.parent.parent/'extended'/(r['source']+'.json')
                    if meta.is_file():
                        parent=json.loads(meta.read_text())
                        new=json.loads((WORK/'pred'/(key+'.json')).read_text())['fixedVF']
                        old[-1]['p8_order']=parent['meta']['selected']
                        f1={item['order']:item for item in parent['rows']}
                        f2={item['order']:item for item in new['history']}
                        for index in sorted(set(f1)|set(f2)):
                            a,b=f1.get(index,{}),f2.get(index,{})
                            orders.append(dict(object=r['object'],condition=r['condition'],id=key,order=index,
                                p8_aicc=a.get('aicc'),control_aicc=b.get('score'),p8_stop=a.get('stop'),
                                control_stop=b.get('stop'),p8_selected=int(parent['meta']['selected']==index),
                                control_selected=int(new['order']==index)))
    if old:table('parent_check.csv',old)
    if orders:table('parent_order.csv',orders)
    summary=dict(recomputed_rows=len(rows),max_relative_score_diff=float(max(diffs)),
                 identical_no_event_sweeps=len(checks)//2,parent_views=len(old))
    if old:
        summary.update(max_old_GLS_diff=max(r['GLS_abs_max'] for r in old),
                       max_old_vf_diff=max(r['vf_abs_max'] for r in old))
    table('verification.csv',[summary])
    print('Verification',summary)
if __name__=='__main__':run()
