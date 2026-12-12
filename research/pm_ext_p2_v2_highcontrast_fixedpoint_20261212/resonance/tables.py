"""Reduce sealed controls to paired tables. Recheck raw decisions before summarizing."""
from moments import *
from math import comb
import grade,shutil
E=HERE/'evidence'
E.mkdir(exist_ok=True)
ORDER=['DBIM','Fisher','CIE','Sweep','Bare','Port','Soft','SoftPort','PortLM','SweepPort']
measure_keys=['fine_rel','fine_inside','fine_background','fine_iou','fine_vol','H1','H2','fitn','H1n','H2n',
          'H1sigma','H2sigma','pole_gap','V_rel','wall','cpu','selected_s','audits']
def only(records,**kwargs):return [r for r in records if all(str(r[k])==str(v) for k,v in kwargs.items())]
def arr(rows,k):return np.array([float(t[k]) for t in rows])
def pair(p,q,k):
    assert [r['target'] for r in p]==[r['target'] for r in q]
    v=arr(p,k);z=arr(q,k)
    mask=(1 if k in ['fine_iou','pass_fine'] else -1)*(v-z)
    win=int(np.sum(mask>0));loss=int(np.sum(mask<0))
    n=win+loss
    pv=min(1.,2*sum(comb(n,i) for i in range(min(win,loss)+1))/(2**n))
    return dict(other=q[0]['method'],metric=k,wins=win,losses=loss,ties=len(p)-n,
                median_advantage=np.median(mask),p_two_sided=pv)
def one(batch,display=True):
    path=ROOT/batch
    cohort='challenge' if batch in ('confirm','cross') else 'fresh' if batch in ('blind','swaps','allfreq') else 'fixed'
    if batch.startswith('order_'):
        cohort=batch.split('_',1)[1]
        path=ROOT/'stagger'/cohort
    seal,items=grade.read_seal(path)
    states={};traces=[];reasons=[]
    for t,m,f in items:
        r=grade.check_decision(path,ROOT/cohort,f,seal)
        with np.load(f) as z:
            model=str(z['model']);states[t,m]=model
        history=grade.read_csv(f.with_suffix('.csv'))
        best=np.inf
        for j,row in enumerate(history):
            if float(row['sec'])<=float(r['budget']):
                best=min(best,float(row['train']))
            if row['reason']:
                reasons.append(dict(batch=batch,target=t,method=m,stage=row['stage'],index=j,
                     stop=row['reason'],sec=row['sec'],train=row['train'],best=best))
            if j%4==0 or j in [len(history)-1,r['selected']] or row['reason']:
                traces.append(dict(target=t,method=m,stage=row['stage'],index=j,sec='%.6f'%float(row['sec']),
                    train='%.10g'%float(row['train']),best='%.10g'%best,selected=int(j==r['selected'])))
    scores=grade.read_csv(path/'scores.csv')
    assert len(scores)==2*len(items)
    for row in scores:
        assert int(row['pass_fine'])==int(float(row['fine_rel'])<.5 and float(row['fine_iou'])>.5 and
                                      max(float(row['H1']),float(row['H2']))<.3)
        row['model']=states[row['target'],row['method']]
    save_csv(E/(batch+'.csv'),scores)
    save_csv(E/(batch+'_trace.csv'),traces)
    save_csv(E/(batch+'_stops.csv'),reasons)
    if batch.startswith('dev') or batch in ('allfreq','cross') or batch.startswith('order_'):return
    assert len(items)==dict(blind=120,known=90,confirm=100,swaps=72)[batch]
    comparisons=[];summary=[]
    for n in (32,24):
        main=only(scores,reference=n)
        base=only(main,method='SoftPort')
        order=([k for k in ORDER if k!='SweepPort']+['BareLM'] if batch=='confirm' else
               sorted(set(v['method'] for v in scores)) if batch=='swaps' else ORDER)
        for method in order:
            rows=only(main,method=method)
            gate=arr(rows,'pass_fine').sum()
            noisy=sum(float(r['fine_rel'])<.5 and float(r['fine_iou'])>.5 and
                      max(float(r['H1n']),float(r['H2n']))<.3 for r in rows)
            record=dict(batch=batch,method=method,n=n,count=len(rows),passed=int(gate),noisy=noisy,
               shapes=sum(r['model']!='voxel' for r in rows),limited=len(only(rows,stop='limit')),
               timeouts=len(only(rows,stop='timeout')),total=arr(rows,'wall').sum(),maximum=arr(rows,'wall').max(),
               **{k:np.median(arr(rows,k)) for k in measure_keys})
            summary.append(record)
            if display and n==32:print(method,int(gate),noisy,record['shapes'],*(f"{record[k]:.5g}" for k in ('fine_rel','fine_iou','H1','H2','wall')))
            if method!='SoftPort' and batch!='swaps':
                for k in ('pass_fine','fine_rel','fine_iou','H1','H2'):
                    comparisons.append(dict(batch=batch,reference=n,primary=int(n==32 and k=='pass_fine' and ((batch=='blind' and method=='DBIM') or
                              (batch=='confirm' and method=='CIE'))),**pair(base,rows,k)))
    save_csv(E/(batch+'_summary.csv'),summary)
    if comparisons:save_csv(E/(batch+'_paired.csv'),comparisons)
    print(batch,'pass 24',[(r['method'],r['passed']) for r in summary if r['n']==24])
    print(batch,'elapsed',arr(scores,'wall').sum()*.5,arr(scores,'wall').max(),'residual',arr(scores,'residual').max())
def main():
    for f in sorted(ROOT.glob('*_check.csv')):shutil.copyfile(f,E/f.name)
    for cohort in ('fixed','fresh','challenge'):
        for f in ['manifest','grid_shift']:shutil.copyfile(ROOT/cohort/(f+'.csv'),E/(cohort+'_'+f+'.csv'))
    for key in ('dev1','dev2','dev3','blind','known','swaps','confirm','allfreq'):one(key)
    one('cross')
    for name in ['fresh','challenge']:one('order_'+name)
    shutil.copyfile(ROOT/'stagger/replay.csv',E/'order_replay.csv')
    for k in ('confirm_prefix','confirm_remesh','cross_prefix'):
        shutil.copyfile(ROOT/'cross'/(k+'.csv'),E/(k+'.csv'))
    for f in ['noise','prefix','remesh','directions','spectra']:shutil.copyfile(ROOT/'post'/(f+'.csv'),E/(f+'.csv'))
    shutil.copyfile(ROOT/'tail/replay.csv',E/'replay.csv')
if __name__=='__main__':
    if len(sys.argv)>1:
        for k in sys.argv[1:]:one(k)
    else:main()

