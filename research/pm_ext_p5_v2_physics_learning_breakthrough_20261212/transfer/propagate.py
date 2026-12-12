"""Compare the pre-registered network-only probes with their formally audited endpoints."""
from evaluate import *
from gallery import GROUPS
from collections import Counter
ARMS='AXLV'
def rms(x,s):
    return float(np.sqrt(np.mean(np.abs(x)**2)/2.)/s)
def material(n,t):
    fg=n>=.3;mask=t>=.3
    return dict(l2=float(np.linalg.norm(n-t)/np.linalg.norm(t)),
                iou=float((fg & mask).sum()/(fg | mask).sum()))
def logcost(v,base,key):
    scale=float(base['Qnorm' if key=='transfer' else 'Hnorm'])
    return float(np.log1p(float(v[key])**2/(float(base[key])**2+
                              1e-8*scale**2*float(base['e2'])/13824+1e-24)))
def read_all():
    verify()
    seal=read(E7/'suggestion_seal.json')
    assert seal['complete'] and seal['records']==216
    end=records('scores')
    physical=records('forecast_audit');project=records('project_audit')
    assert len(physical)==216 and len(project)==120
    physical=[q for q in physical if q['arm'] in ARMS]
    assert len(physical)==96
    rows=[];pace=timer()
    for case in range(24):
        g='old' if case<12 else 'trans'
        i=(case//2)%6;target=GROUPS[g][i][0]
        db=(70,80)[case%2]
        def fd(key):return key+'_'+str(db)
        base=unique(project,case=case,arm='h')
        with np.load(truthfile(g,target)) as z:
            t=z['x_fine']
            for j,tag in enumerate(ARMS,1):
                pace()
                info=dict(case=case,group=g,target=target,snr=db,arm=tag)
                y,sig=raw(dict(info,idx=i))
                physical_row=unique(physical,case=case,arm=tag)
                ref=unique(end,target=target,snr=db,arm=tag)
                q=unique(project,case=case,arm=tag)
                with np.load(Y/'results'/g/f'{g}{i:02d}_{db}_{tag}.npz') as p:
                    n=p['learned'].reshape(t.shape)
                    assert np.array_equal(quant(rf.mirror(y)),p['input'])
                    y=p['input']
                    assert abs(rms(take_upper(p['end_fit']-y),sig)-float(ref['fit_sigma']))<1.e-7
                    h=p['frozen'].reshape(t.shape)
                    for m,record in [(n,q),(h,base)]:
                        err=m/(1+m/3)-t/(1+t/3)
                        assert np.isclose((err**2).sum(),float(record['e2']),rtol=1.e-11)
                with np.load(Y/f'project/arrays/{case:02d}.npz') as mat:
                    for k in ['low_before','low_after','transfer','direct','independent']:
                        val=float(np.linalg.norm(mat[k][:,j]))
                        assert np.isclose(val,float(q[k]),rtol=1.e-10,atol=1.e-12)
                        info[k]=val
                    diff=mat['transfer'][:,j]-mat['independent'][:,j]
                    info['relative_diff']=float(np.linalg.norm(diff)/max(1.e-20,info['transfer']))
                info.update(**material(n,t),status=physical_row['status'],
                      transfer_cost=logcost(q,base,'transfer'),direct_cost=logcost(q,base,'direct'),
                      final_fit=float(ref['fit_sigma']),final_l2=float(ref['native_l2']),
                      final_iou=float(ref['native_iou']),final_h1=float(ref['h1_sigma']),final_h2=float(ref['h2_sigma']))
                if info['status']=='ok':
                    with np.load(Y/f'forecast/arrays/{case:02d}_{tag}.npz') as a:
                        info['fit']=rms(take_upper(a['fit']-y),sig)
                        info['band4']=rms(take_upper(a['fit'][-1]-y[-1]),sig)
                        for k in ['h1','h2']:
                            er=a[k]-z[fd(k)]
                            if k=='h2':er=take_upper(er)
                            assert er.size==(768 if k=='h1' else 240)
                            info[k]=rms(er,float(z[fd(k+'_sigma')]))
                        info['waves']=int(info['h1']<=9. and info['h2']<=12.)
                rows.append(info)
    assert len(rows)==seal['networks']==24*len(ARMS)==96
    assert len(rows)+seal['prefixes']==seal['records']==216
    assert {(v['case'],v['arm']) for v in rows}=={(i,a) for i in range(24) for a in ARMS}
    write_csv(E7/'suggestions.csv',rows)
    print('Proposals',Counter(r['status'] for r in rows),'projection discrepancy',max(r['relative_diff'] for r in rows))
    return rows
def summarize(rows):
    data=[];stats=[];effects=[];totals=[]
    keys='low_before low_after direct transfer direct_cost transfer_cost l2 iou fit band4 h1 h2 final_l2 final_iou final_fit final_h1 final_h2'.split()
    for g,objects in GROUPS.items():
        for name,_ in objects:
            for arm in ARMS:
                rs=select(rows,group=g,target=name,arm=arm);assert len(rs)==2
                z=dict(group=g,target=name,arm=arm)
                z.update({k:mean(rs,k) for k in keys if all(k in r for r in rs)})
                data.append(z)
            a=data[-4]
            for u in data[-3:]:
                v=dict(group=g,target=name,ref=u['arm'])
                for k in keys:
                    if k in a and k in u:v[k]=(a[k]-u[k])*(-1 if 'iou' in k else 1)
                for prefix,key in [('', 'suggestion'),('final_', 'endpoint')]:
                    h=[prefix+'h1',prefix+'h2']
                    if all(k in v for k in h):
                        v[key+'_both']=int(all(v[k]<0 for k in h))
                        v[key+'_both_lost']=int(all(v[k]>0 for k in h))
                effects.append(v)
        for arm in ARMS:
            s=select(data,group=g,arm=arm)
            rs=select(rows,group=g,arm=arm)
            stats.append(dict(group=g,arm=arm,failures=sum(q['status']!='ok' for q in rs),
                waves=sum(q.get('waves',0) for q in rs),**{k:mean(s,k) for k in keys if all(k in r for r in s)}))
        for ref in 'XLV':
            v=select(effects,group=g,ref=ref);assert len(v)==6
            for k in keys:
                r=dict(group=g,ref=ref,metric=k,n=sum(k in a for a in v))
                if r['n']==6:
                    dif=np.array([a[k] for a in v])
                    loo=(sum(dif)-dif)/5
                    r.update(delta=float(dif.mean()),wins=int(sum(dif<0)),
                             min_loo=float(min(loo)),max_loo=float(max(loo)),wins_loo=int(sum(loo<0)))
                    if k in ('l2','iou','h1','h2','fit'):
                        final=np.array([a['final_'+k] for a in v])
                        r.update(win_to_loss=int(sum((dif<0)&(final>0))),loss_to_win=int(sum((dif>0)&(final<0))))
                totals.append(r)
    for name,table in [('by_object',data),('means',stats),('effects',effects),('contrasts',totals)]:
        write_csv(E7/f'suggestion_{name}.csv',table)
if __name__=='__main__':summarize(read_all())
