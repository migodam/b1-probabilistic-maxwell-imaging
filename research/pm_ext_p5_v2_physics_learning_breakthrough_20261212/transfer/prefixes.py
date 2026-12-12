"""Two-step readouts. Run only after the operating point and every auxiliary forecast are sealed."""
from propagate import *
MEASURES=('l2','iou','fit','h1','h2')
def compute():
    lock,batch=verify();assert lock['step']==3
    seal=read(E7/'suggestion_seal.json')
    assert seal['complete'] and seal['prefixes']==120
    forecast=records('forecast_audit')
    end=records('scores');all_rows=[];pace=timer()
    for case in range(24):
        g='old' if case<12 else 'trans'
        i=case//2%6;db=(70,80)[case%2]
        n=GROUPS[g][i][0]
        with np.load(truthfile(g,n)) as z:
            for arm in 'AXLVC':
                st=unique(forecast,case=case,arm=arm+'2')
                r=unique(end,arm=arm,target=n,snr=db)
                item=dict(case=case,group=g,snr=db,target=n,arm=arm,status=st['status'])
                f=Y/f'results/{g}/{g}{i:02d}_{db}_{arm}.npz'
                with np.load(f) as q:
                    m=q['last_history'][2]
                    assert m.shape==(24,24,24)
                    d=q['input']
                    item.update(material(m,z['x_fine']))
                    item['same_last']=int(np.array_equal(m,q['end_material']))
                    if st['status']=='ok':
                        sig=float(read(f.with_suffix('.json'))['sigma'])
                        with np.load(Y/f'forecast/arrays/{case:02d}_{arm}2.npz') as p:
                            item['fit']=rms(take_upper(p['fit']-d),sig)
                            for k in ('h1','h2'):
                                diff=p[k]-z[f'{k}_{db}']
                                if k=='h2':diff=take_upper(diff)
                                item[k]=rms(diff,float(z[f'{k}_sigma_{db}']))
                            item['waves']=int(item['h1']<=9 and item['h2']<=12)
                            if arm=='V':
                                assert item['same_last']
                                for k in ('fit','h1','h2'):
                                    diff=p[k]-q['end_'+k]
                                    item['replay_rel_'+k]=float(np.linalg.norm(diff)/np.linalg.norm(q['end_'+k]))
                for k,col in zip(MEASURES,('native_l2','native_iou','fit_sigma','h1_sigma','h2_sigma')):
                    item['final_'+k]=float(r[col])
                    if k in item:item['change_'+k]=item['final_'+k]-item[k]
                all_rows.append(item)
                pace()
    assert len(all_rows)==120
    write_csv(E7/'prefixes.csv',all_rows)
    trial=[];by=[]
    for g,objects in GROUPS.items():
        for n,_ in objects:
            a=select(all_rows,target=n,arm='A')
            v=select(all_rows,target=n,arm='V')
            assert len(a)==len(v)==2
            for k in MEASURES:
                if not all(k in o for o in a+v):continue
                sign=-1 if k=='iou' else 1
                def value(rs,col=k):return sign*mean(rs,col)
                matched=value(a)-value(v)
                extra=value(a,'final_'+k)-value(a)
                replay=value(v)-value(v,'final_'+k)
                diff=value(a,'final_'+k)-value(v,'final_'+k)
                assert abs(diff-matched-extra-replay)<1.e-10
                by.append(dict(group=g,target=n,metric=k,matched=matched,extra=extra,replay=replay,total=diff))
        for k in MEASURES:
            vals=select(by,group=g,metric=k)
            out=dict(group=g,metric=k,n=len(vals))
            if len(vals)==6:
                for comp in ('matched','extra','replay','total'):
                    out[comp]=mean(vals,comp)
                    out[comp+'_wins']=sum(q[comp]<0 for q in vals)
                    out[comp+'_maxabs']=max(abs(q[comp]) for q in vals)
            trial.append(out)
    write_csv(E7/'prefixes_by_material.csv',by)
    write_csv(E7/'prefixes_summary.csv',trial)
    compare_steps(all_rows)
    print(len(all_rows),'prefixes',Counter(r['status'] for r in all_rows))
def compare_steps(all_rows):
    proposals=records('suggestions')
    parts=[];counts=[]
    for group,items in GROUPS.items():
        for ref in ['X','L','V']:
            for k in ['l2','h1','h2']:
                for tag,source,col in [('proposal',proposals,k),('two',all_rows,k),('endpoint',all_rows,'final_'+k)]:
                    block=[]
                    for target,_ in items:
                        left=select(source,target=target,arm='A')
                        right=select(source,target=target,arm=ref)
                        assert len(left)==len(right)==2
                        if not all(w.get(col) is not None and w.get(col)!='' for w in left+right):continue
                        a,b=mean(left,col),mean(right,col)
                        item=dict(group=group,reference=ref,metric=k,stage=tag,target=target,
                                  A=a,other=b,delta=a-b,A_wins=int(a<b))
                        block.append(item);parts.append(item)
                    key=dict(group=group,reference=ref,metric=k,stage=tag,n=len(block))
                    if len(block)==len(items):
                        key.update(A=mean(block,'A'),other=mean(block,'other'),delta=mean(block,'delta'),
                                   A_wins=sum(w['A_wins'] for w in block))
                    counts.append(key)
    write_csv(E7/'stages_by_object.csv',parts)
    write_csv(E7/'stages.csv',counts)
if __name__=='__main__':compute()
