"""Pre-score portfolio selection and a separate, post-seal rank diagnostic."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
from compare import ART,FORMAL,HERE,M,K,SETS,REPORT,ALL,write,comparison,retrieve
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def choose():
    root=ART/'formal'
    receipt=json.loads((root/'sealed.json').read_text())
    assert receipt['complete'] and tuple(receipt['methods'])==M and len(receipt['cases'])==9
    assert all(sha(root/p)==h for p,h in receipt['files'].items())
    result=dict(source=sha(root/'sealed.json'),choice_script=sha(Path(__file__)),
                addition=sha(HERE/'POOL_FREEZE_ZH.md'),cases={})
    for ident in receipt['cases']:
        common=json.loads((root/'runs'/(ident+'_common.json')).read_text())
        paid=[]
        for method in M:
            name=ident+'_'+method
            data=json.loads((root/'runs'/(name+'.json')).read_text())
            assert data['shared_s']==common['arm_s']
            f='predictions/full/'+name+'.npz'
            j=int(data['selected'])
            with np.load(root/f) as pred:
                assert int(pred['selected'])==j
                forecast=float(pred['seconds'])
            error,index=min((r['train'],r['i']) for r in data['history'] if r['n']==22 and r['nf']==4)
            assert index==j
            paid.append(dict(method=method,selected=j,train=error,private_s=data['arm_s'],forecast_s=forecast,
                             prediction=f,sha256=receipt['files'][f]))
        ranking=sorted(paid,key=lambda r:r['train'])
        result['cases'][ident]=dict(selected=ranking[0]['method'],shared_s=common['arm_s'],ordered=ranking,
                 training_s=common['arm_s']+sum(x['private_s'] for x in paid))
    return result
def seal():
    result=choose()
    FORMAL.mkdir(exist_ok=True)
    path=FORMAL/'portfolio.json'
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print('portfolio',sha(path),[r['selected'] for r in result['cases'].values()])
def score():
    sealed=json.loads((FORMAL/'portfolio.json').read_text())
    assert sealed==choose()
    records=[];ranks=[];summary=[]
    for grid in (24,32):
        allrows=retrieve(grid,'full')
        scan=[]
        for c in ALL:
            ident=allrows[c,M[0]]['ident']
            order=sealed['cases'][ident]
            best=order['selected']
            winner=allrows[c,best]
            outcomes={m:allrows[c,m] for m in M}
            for i,x in enumerate(order['ordered']):
                assert x['train']==float(outcomes[x['method']]['train_delta'])
                gains={}
                for k in K:
                    val=float(outcomes[x['method']][k])
                    scores=[float(allrows[c,m][k]) for m in M]
                    good=1 if k=='iou_30' else -1
                    gains['rank_'+k]=1+sum(good*(y-val)>1e-12 for y in scores)
                    gains['gap_'+k]=max(good*(y-val) for y in scores)
                ranks.append(dict(grid=grid,target=c,ident=ident,method=x['method'],order=i+1,
                  train=x['train'],**{k:outcomes[x['method']][k] for k in K},**gains))
                if i==0:bestgains=gains
            better_both=[];better_all=[]
            for m in M:
                test=comparison(outcomes[m],winner)
                if test['four']:better_all.append(m)
                if test['win_h1'] and test['win_h2']:better_both.append(m)
            row=dict(grid=grid,target=c,ident=ident,winner=best,order=' > '.join(x['method'] for x in order['ordered']),
                     shared_s=order['shared_s'],paid_s=order['training_s'],single_s=winner['paid_s'],
                     **{k:winner[k] for k in REPORT if k!='paid_s'},**bestgains,
                     dominated_four='|'.join(better_all),dominated_held='|'.join(better_both))
            records.append(row)
            scan.append(row)
        for group in ('all','dev','other'):
            use=[r for r in scan if r['target'] in SETS[group]]
            totals={k:np.median([float(r[k]) for r in use]) for k in (*REPORT,*bestgains)}
            tags=dict(grid=grid,subset=group,n=len(use),**totals)
            tags.update({'best_'+k:sum(q['rank_'+k]==1 for q in use) for k in K})
            tags.update(dominated_both=sum(bool(q['dominated_held']) for q in use),
                        dominated_four=sum(bool(q['dominated_four']) for q in use))
            for m in M:
                comparisons=[comparison(r,allrows[r['target'],m]) for r in use]
                tags['beats_'+m]=sum(i['four'] for i in comparisons)
            summary.append(tags)
    write(HERE/'portfolio.csv',records)
    write(HERE/'portfolio_ranks.csv',ranks)
    write(HERE/'portfolio_summary.csv',summary)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='score':score()
    else:raise ValueError('seal or score')
