"""Retrospective, descriptive decomposition. No new predictions, hyperparameters or readout calls."""
from grade import *
def run():
    receipt,p,mat=sealed()
    assert read_json(BASE/'verification.json')['count']==48
    truth=protected()['truth_fine']
    rows=[];tests=[]
    for i,obj in enumerate(OBJECTS):
        t=truth[i].ravel()
        path={}
        for arm in ('N','L','B'):
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            trace,qps,record,inf=json.loads(str(x['trace_json']))
            states=[s for s in trace if s['n']==12]
            z=[(s,v) for s,v in zip(states,x['probes12']) if s['accepted']]
            start=[(s,v) for s,v in z if s['stage']!='details'][-1]
            progress=[start]+[(s,v) for s,v in z if s['stage']=='details']
            assert np.array_equal(progress[0][1],x['u0'])
            assert np.array_equal(progress[-1][1],x['u'])
            path[arm]=[]
            for j,(s,v) in enumerate(progress):
                r=dict(object_id=obj,panel=group(i),arm=arm,accepted_steps=j,
                       total_steps=record['accepted_detail'],anchor_plus_fit_s=s['charged_s'],
                       raw_sse=s['sse'],rel_l2=np.linalg.norm(v-t)/np.linalg.norm(t),
                       iou=np.sum((v>=.35)&(t>=.35))/np.sum((v>=.35)|(t>=.35)),
                       displacement=np.linalg.norm(v-x['u0']))
                path[arm].append(r);rows.append(r)
        for left,right in [('B','N'),('B','L'),('N','L')]:
            a,b=path[left],path[right]
            common=min(len(a),len(b))-1
            assert common>=1
            row=dict(object_id=obj,panel=group(i),contrast=left+'-'+right,
                    left_steps=len(a)-1,right_steps=len(b)-1,common_steps=common)
            for key in ('rel_l2','iou','raw_sse'):
                start=a[1][key]-b[1][key]
                prefix=a[common][key]-b[common][key]
                last=a[-1][key]-b[-1][key]
                after=(a[-1][key]-a[common][key])-(b[-1][key]-b[common][key])
                assert abs(last-prefix-after)<1.e-9
                row.update({key+'_first':start,key+'_prefix':prefix,key+'_suffix':after,key+'_end':last})
            tests.append(row)
    save_csv(BASE/'path_materials.csv',rows)
    save_csv(BASE/'matched_steps.csv',tests)
    for cohort in ('replay','new'):
        for tag in ('B-N','B-L','N-L'):
            r=[q for q in tests if q['panel']==cohort and q['contrast']==tag]
            print(cohort,tag,len(r),'left smaller Rel-L2 at first, common and final step',
                *[sum(int(w['rel_l2_'+z]<0) for w in r) for z in ('first','prefix','end')])
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
