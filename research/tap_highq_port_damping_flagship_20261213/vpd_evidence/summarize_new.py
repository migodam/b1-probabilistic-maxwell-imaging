"""All summary tables from physical endpoint scores. Never pools cohorts."""
from plots import *
from scipy.stats import binomtest
import shutil,math
def write(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (E/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader();w.writerows(rows)
def pair(rows,keys,ref='VPD'):
    out=[]
    methods=list(dict.fromkeys(r['method'] for r in rows))
    for m in methods:
        if m==ref:continue
        lhs=sel(rows,method=ref);rhs=sel(rows,method=m)
        assert len(lhs)==len(rhs)
        key=lambda r:tuple(r[k] for k in keys)
        lhs=sorted(lhs,key=key);rhs=sorted(rhs,key=key)
        assert len({key(r) for r in lhs})==len(lhs)
        assert list(map(key,lhs))==list(map(key,rhs))
        a=arr(lhs,'passed').astype(bool);b=arr(rhs,'passed').astype(bool)
        wins=(a&~b).sum();loss=(b&~a).sum()
        p=binomtest(wins,wins+loss).pvalue if wins+loss else 1.
        item=dict(ref=ref,method=m,n=len(lhs),both=(a&b).sum(),win=wins,loss=loss,neither=(~a&~b).sum(),
              exact_p=p if len(lhs)<=12 else '')
        for k in ['fine_rel','fine_iou','H1','H2']:
            v=(arr(lhs,k)-arr(rhs,k))*(1 if k!='fine_iou' else -1)
            item[k+'_better']=int((v<0).sum())
            item[k+'_diff']=np.median(v)*(1 if k!='fine_iou' else -1)
        out.append(item)
    return out
def summary(rows,cols=['method']):
    out=[]
    for key in dict.fromkeys(tuple(r[k] for k in cols) for r in rows):
        tags=dict(zip(cols,key));v=sel(rows,**tags)
        r=dict(**tags,n=len(v),joint=int(arr(v,'passed').sum()),waves=int(arr(v,'waves').sum()),
            material=int((arr(v,'fine_rel')<.50).sum()),iou=int((arr(v,'fine_iou')>.50).sum()),
            projected=int(arr(v,'projected').sum()))
        for k in ('fine_rel','fine_iou','H1','H2','fine_inside','fine_background','fine_volume','train',
                  'H1_total','H2_total','H1_noisy','H2_noisy','floor'):
            if k in v[0]:r[k]=med(v,k)
        if 'wall' in v[0]:
            r.update(time=sum({row['batch']:float(row['wall']) for row in v}.values()),
                timed_out=len({row['batch'] for row in v if row['stop']=='timeout'}))
        if 'replay' in v[0]:r.update(replay_max=np.max(abs(arr(v,'train')-arr(v,'replay'))))
        out.append(r)
    return out
def cp(src,name):
    shutil.copyfile(src,E/(name+'.csv'))
def run(part):
    home=D/('grade_'+part)
    if part=='balls':
        cp(D/'balls'/'summary.csv','basin')
        if (D/'balls'/'polish.csv').exists():cp(D/'balls'/'polish.csv','polish')
        if (D/'yee'/'comparison.csv').exists():cp(D/'yee'/'comparison.csv','yee')
        for key in ['transfer','background']:
            if (D/'yee'/(key+'.csv')).exists():cp(D/'yee'/(key+'.csv'),key)
    elif part=='smallshift':
        dest=D/'smallshift'/'grade_phase'
        rows=rd(dest/'results.csv')
        write('smallshift',rows)
        cp(dest/'timing.csv','smallshift_clock')
        write('small_q',summary(rows,['q','method']))
        write('small_all',summary(rows))
        write('small_pairs',pair(rows,['oid']))
    elif part=='std':
        cp(D/'std'/'resolution.csv','resolution')
    elif part=='switched':
        now=rd(D/'switched'/'switched.csv')
        old=rd(Z.parent/'evidence'/'hardware_results.csv')
        write('switched',now)
        write('coverage',summary(now+old,['method','layout']))
    else:
        rows=rd(home/'results.csv')
        cp(home/'timing.csv',part+'_clock')
        if part=='phase':
            old=[dict(r,oid=r['id'],method='Original_VPD' if r['method']=='Port' else r['method']) for r in rd(Z.parent/'evidence'/'phase_results.csv') if r['method'] in ('Port','DBIM','Hop','CIE')]
            write('phase',rows)
            write('phase_q',summary(rows+old,['q','method']))
            write('phase_all',summary(rows+old))
            write('phase_cells',summary(rows+old,['q','eps','snr','method']))
            write('phase_shapes',summary(rows+old,['obj','method']))
            write('phase_pairs',pair(rows+old,['oid']))
        elif part in ('primary','bands'):
            prefix=rd(home/'prefix.csv')
            if part=='primary':
                rows+=rd(D/'grade_currents'/'results.csv')
                prefix+=rd(D/'grade_currents'/'prefix.csv')
                cp(D/'grade_currents'/'timing.csv','currents_clock')
            grouping=['band'] if part=='bands' else []
            write(part,rows)
            write(part+'_summary',summary(rows,grouping+['method']))
            write(part+'_prefix',summary(prefix,grouping+['view','method']))
            pairs=[]
            for k in ([1,2,3] if part=='bands' else [3]):
                pairs.extend(dict(band=k,**p) for p in pair(sel(rows,band=k),['oid']))
            if part=='primary':pairs+=pair([r for r in rows if r['method'] in ['CIE','VPD_CIE','CIE_Reset']],['oid'],'VPD_CIE')
            write(part+'_pairs',pairs)
            if (home/'direction.csv').exists():
                directions=rd(home/'direction.csv')
                cp(home/'direction.csv',part+'_direction')
                res=[]
                keys=('band','method','delta','tone')
                for k in dict.fromkeys(tuple(r[kk] for kk in keys) for r in directions):
                    tags=dict(zip(keys,k))
                    if float(tags['delta']) not in (0.,1.5,12.):continue
                    v=sel(directions,**tags)
                    res.append(dict(**tags,ratio=v[0]['ratio'],n=len(v),cos=med(v,'cosine'),positive=int((arr(v,'cosine')>0).sum()),
                      lead_plus=int((arr(v,'lower')>0).sum()),lead_minus=int((arr(v,'upper')<0).sum()),
                      plus05=int((arr(v,'plus05')>0).sum()),minus05=int((arr(v,'minus05')>0).sum()),
                      plus10=int((arr(v,'plus10')>0).sum()),minus10=int((arr(v,'minus10')>0).sum()),
                      covered_plus=int((arr(v,'plus_mean')<arr(v,'mean_true')).sum()),
                      covered_minus=int((arr(v,'minus_mean')<arr(v,'mean_true')).sum())))
                write(part+'_signals',res)
if __name__=='__main__':
    for part in (sys.argv[1:] or ['balls','phase','primary','bands','std','switched','smallshift']):run(part)
