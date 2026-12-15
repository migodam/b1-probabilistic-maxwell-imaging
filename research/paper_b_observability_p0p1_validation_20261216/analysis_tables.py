"""Resample material identities and assembly identities separately. No pooling of 100 pairs as iid."""
from study import *
from scipy.stats import rankdata
from itertools import combinations
def ci(x):
    return np.quantile(x,[.025,.975],axis=0)
def key(n,s):return n+' '+s
def win(a,b,hi=False):
    delta=(a-b)*(-1 if hi else 1)
    return dict(wins=int((delta<-1.e-10).sum()),ties=int((abs(delta)<=1.e-10).sum()),losses=int((delta>1.e-10).sum()))
def rho(x,y):
    a=rankdata(x);a-=a.mean()
    b=rankdata(y,axis=-1);b-=b.mean(-1,keepdims=True)
    return b@a/(np.linalg.norm(a)*np.linalg.norm(b,axis=-1))
def summary():
    rows=cb.csvread(DATA/'results.csv')
    rng=np.random.default_rng(16121901)
    ir,ic=rng.integers(0,10,(2,10000,10))
    stats=[];targets=[];paired=[];corr=[]
    measures=['rel','IoU','inside','bg_rms','excess','H','O','rms','total_sec','total_calls']
    calibration={r['layout']:r for r in cb.csvread(DATA/'metrics.csv') if r['solver']=='RWG' and r['background']=='sphere' and r['assembly']=='known' and r['schedule']=='plan'}
    for env in ('nominal','offset'):
        R=[r for r in rows if (int(r['assembly'])==0)==(env=='nominal')]
        K=list(dict.fromkeys((r['layout'],r['strategy']) for r in R))
        na=1 if env=='nominal' else 10
        results={}
        for n,method in K:
            q=sorted([r for r in R if r['layout']==n and r['strategy']==method],key=lambda r:(int(r['target']),int(r['assembly'])))
            assert len(q)==10*na and len({(int(r['target']),int(r['assembly'])) for r in q})==len(q)
            meta=dict(condition=env,layout=n,strategy=method)
            row=dict(**meta,materials=10,assemblies=na,count=len(q),triggered=sum(int(r['trigger']) for r in q),
                     dual_wave=sum(int(r['both']) for r in q),capped=sum(r['stop']=='limit' for r in q),
                     wall_sum=sum(float(r['total_sec']) for r in q),cpu_sum=sum(float(r['total_cpu']) for r in q))
            per=[dict(**meta,target=j+1,triggered=sum(int(r['trigger']) for r in q[j*na:(j+1)*na])) for j in range(10)]
            for measure in measures:
                arr=np.asarray([float(r[measure]) for r in q]).reshape(10,na)
                med=np.median(arr,axis=1)
                if na>1:
                    within=np.median(arr[:,ic],axis=-1)
                    boot=within[ir,np.arange(len(ir))[:,None]]
                    lo,hi=ci(within.T)
                else:
                    boot=med[ir];lo=hi=['']*10
                grand=np.median(boot,axis=1)
                row[measure]=np.median(med)
                row[measure+'_lo'],row[measure+'_hi']=ci(grand)
                for j,item in enumerate(per):
                    item[measure]=med[j];item[measure+'_lo']=lo[j];item[measure+'_hi']=hi[j]
                if measure in ('rel','IoU','H','O'):results[n,method,measure]=(arr,med,boot,grand)
            targets+=per;stats.append(row)
        pairs=[]
        for method in ('zero','switched'):
            pairs.extend(((n,method),(m,method)) for n,m in combinations(ARMS[::-1],2))
        pairs.extend(((n,'switched'),(n,'zero')) for n in ARMS)
        if na==1:
            for n in LAYOUTS:
                pairs.extend(((n,a),(n,b)) for a,b in [('sphere','zero'),('continuation','zero'),('continuation','sphere')])
                if n in ('R3','G3'):
                    pairs.extend(((n,'VPD'),(n,b)) for b in ('zero','sphere','continuation','restart'))
                    pairs.append(((n,'restart'),(n,'zero')))
        for (n,sa),(m,sb) in pairs:
            for measure in ('rel','IoU','H','O'):
                a,x,ax,ag=results[n,sa,measure];b,y,bx,bg=results[m,sb,measure]
                lo,hi=ci(np.median(ax-bx,axis=1))
                other=win(a,b,measure=='IoU')
                paired.append(dict(condition=env,A=n,method_A=sa,B=m,method_B=sb,metric=measure,
                              paired_median=np.median(x-y),lo=lo,hi=hi,median_gap=np.median(x)-np.median(y),
                              gap_lo=ci(ag-bg)[0],gap_hi=ci(ag-bg)[1],**win(x,y,measure=='IoU'),
                              **{'all_'+k:v for k,v in other.items()}))
        if na==1:
            for how in ('zero','sphere','continuation'):
                for slots in (LAYOUTS,LAYOUTS[1:]):
                    for attr in ('rank','odd','D','E27'):
                        x=np.array([float(calibration[n][attr]) for n in slots])
                        y=np.array([np.median(results[n,how,'rel'][1]) for n in slots])
                        yy=np.column_stack([results[n,how,'rel'][3] for n in slots])
                        low,high=ci(rho(x,yy))
                        loo=[rho(np.delete(x,i),np.delete(y,i)) for i in range(len(x))]
                        corr.append(dict(strategy=how,feature=attr,layouts=len(slots),rho=rho(x,y),lo=low,hi=high,
                                         leave_one_min=min(loo),leave_one_max=max(loo)))
    for k,r in [('summary',stats),('per_target',targets),('pairs',paired),('correlation',corr)]:record(k+'.csv',r)
    raw=cb.csvread(DATA/'all_estimates.csv')
    long=[]
    for r in raw:
        if r['budget']!='144':continue
        a=next(t for t in raw if t['budget']=='48' and all(r[q]==t[q] for q in ('layout','assembly','target','method')))
        long.append({k:r[k] for k in ('layout','assembly','target','method','stop','nfev','sec','cpu')}|
                    {k+'_'+q[x]:s[k] for k in ('rel','IoU','H','O','rms') for q in [('48','144')] for x,s in enumerate((a,r))})
    if long:record('extended.csv',long)
    print('summary',len(stats),'per target',len(targets),'pair comparisons',len(paired),'extended',len(long))
if __name__=='__main__':summary()
