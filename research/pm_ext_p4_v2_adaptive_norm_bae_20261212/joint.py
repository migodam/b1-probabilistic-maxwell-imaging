"""Nested paired summaries. Never treat a prefix, mesh or view as a new independent specimen."""
from assess import *
from collections import defaultdict
MET=['rel_l2','h1_sigma','h2_sigma','iou_30','fine_rel_l2','target_interior_rel_l2','background_rms']
def build(A,extra=False):
    arm='adapt' if extra else 'mid'
    details=[]
    def compare(key,t,ref,b,z):
        r=dict(contrast=ref,target=t,condition=key)
        for k in MET:
            left,right=float(b[k]),float(z[k])
            r[k+'_ref']=left;r[k+'_value']=right
            r[k+'_loss_change']=(right-left)*(-1 if k=='iou_30' else 1)
        r['triple']=int(all(r[k+'_loss_change']<0 for k in MET[:3]))
        r['joint4']=int(r['triple'] and r['iou_30_loss_change']<0)
        r['tie']=int(all(r[k+'_loss_change']==0 for k in MET[:4]))
        details.append(r)
    if A:
        fixed={(x['n'],x['view'],x['target']):x for x in read(RESULTS/'fixed.csv') if x['arm']=='x' and x['readout']=='original'}
        for z in read(RESULTS/('refine_A.csv' if extra else 'images.csv')):
            if z['arm']!=arm:continue
            n,v,t=z['n'],z['view'],z['target']
            compare(n+'_'+v,t,'v8',fixed[n,v,t],z)
            details[-1]['material_limit']=int(float(z['rel_l2'])<=(.22 if v=='ideal' else .26))
    else:
        groups=defaultdict(dict)
        for z in read(RESULTS/'faults.csv')+(read(RESULTS/'refine_C.csv') if extra else []):
            if z['mode']=='parent' and z['k']!='0':groups[z['target'],z['k']][z['method'],z['arm']]=z
        for (t,key),g in sorted(groups.items()):
            for ref in ['heat',arm]:
                compare(key,t,ref,g['base',ref],g['auto',arm])
    table=[]
    for ref in sorted(set(q['contrast'] for q in details)):
        for t in TARGETS:
            v=[q for q in details if q['contrast']==ref and q['target']==t]
            assert len(v)==4
            row=dict(contrast=ref,target=t)
            for k in (['triple','joint4','tie']+(['material_limit'] if A else [])):row[k]=sum(q[k] for q in v)
            for k in MET:
                vals=[p[k+'_loss_change'] for p in v]
                row[k+'_wins']=sum(i<0 for i in vals)
                row[k+'_worst_change']=max(vals)
                row[k+'_worst_at']=v[int(np.argmax(vals))]['condition']
                row[k+'_worst_value']=(min if k=='iou_30' else max)(p[k+'_value'] for p in v)
            table.append(row)
        print(ref,[(k,sum(row[k]==4 for row in table if row['contrast']==ref)) for k in ['triple','joint4']+[k+'_wins' for k in MET[:4]]])
    prefix=('refine_' if extra else '')+('A' if A else 'C')
    csvout(prefix+'_by_object',table);csvout(prefix+'_changes',details)
if __name__=='__main__':
    for a in sys.argv[1:] or ['A','C','refine_A','refine_C']:build(a.endswith('A'),a.startswith('refine_'))

