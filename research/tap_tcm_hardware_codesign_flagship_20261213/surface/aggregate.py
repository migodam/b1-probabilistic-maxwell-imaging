"""Report medians at the independent-object level. Conditions are never pooled as new objects."""
from common import *
from fit import ARMS
def readrows(path): return list(csv.DictReader((DATA/path).open()))
def median(block,keys):
    return {k:np.median([float(r[k]) for r in block]) for k in keys}
def get(block,keys,**cond):
    rows=[x for x in block if all(x[col]==val for col,val in cond.items())]
    assert len(rows)==len(IDS)
    return median(rows,keys)
def run():
    fwd=[];inv=[];comm=[];cost=[];pairs=[];diagn=[]
    for name in ('S1','S2'):
        prefix=name+'_'
        rows=readrows(prefix+'forward.csv')
        for label in sorted(set(x['kind'] for x in rows)):
            fwd.append(dict(array=name,arm=label,
                **get(rows,['dof','combined','train','train_unweighted','held','all','total','empty','cal_train','cal_held','cal_all','smax_measured','rzmin'],kind=label)))
        rows=readrows(prefix+'scores.csv')
        cross=readrows(prefix+'common.csv')
        for a in ARMS:
            arr=[r for r in rows if r['arm']==a]
            success=sum(int(float(r['held_sigma'])<=float(r['gate95'])) for r in arr)
            passive=sum(int(float(r['rzmin'])>=0) for r in arr)
            atlim=sum(min(abs(float(r['eps'])-1.5),abs(float(r['eps'])-5.))<1e-6 for r in arr)
            inv.append(dict(array=name,arm=a,gate95=success,passive=passive,edge=atlim,
                **get(rows,['chi','inside','bg_rms','iou','eps_error','native_chi','native_iou','assd','train_sigma','held_rel','held_abs','held_signal','held_own','held_sigma','alt_held','total_rel'],arm=a)))
            for source in ('S1','S2'):
                comm.append(dict(fitted=source,read=name,arm=a,**get(cross,['held','held_abs','all'],fitted=source,arm=a)))
            trials=readrows(prefix+a+'_trials.csv')
            diagn.append(dict(array=name,arm=a,count=len(trials),max_residual=max(float(r['residual']) for r in trials),
                 max_interp=max(float(r['interp_sigma']) for r in trials),max_smax=max(float(r['smax']) for r in trials),
                 min_rz=min(float(r['rzmin']) for r in trials),min_permit=sum(float(r['residual'])<=1e-7 for r in trials)))
            if a!='S6':
                sel={r['id']:r for r in arr}
                comp=[r for r in rows if r['arm']=='S6']
                wins={k:sum(int(sign*(float(r[k])-float(sel[r['id']][k]))<0) for r in comp)
                      for k,sign in [('chi',1),('iou',-1),('eps_error',1),('held_rel',1),('held_sigma',1),('alt_held',1)]}
                pairs.append(dict(array=name,vs=a,same=sum(r['index']==sel[r['id']]['index'] for r in comp),**wins))
        for file in sorted(DATA.glob(prefix+'*.json')):
            row=json.loads(file.read_text())
            cost.append(dict(array=name,job=file.stem[len(prefix):],**{k:row[k] for k in ['wall_s','cpu_s','rss_mib']}))
    for title,collection in [('forward',fwd),('inversion',inv),('common',comm),('paired',pairs),('diagnostics',diagn),('cost',cost)]:
        table(DATA/(title+'.csv'),collection)
if __name__=='__main__':run()
