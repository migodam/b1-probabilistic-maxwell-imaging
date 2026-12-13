"""Open additive and initial predictions only after all additive jobs were sealed."""
from array_paths import *
from score_arrays import rel,sym
from summarize_arrays import numeric,grouped
from numpy.linalg import solve,norm


def inverse(p,w):
    a,k,q=p
    return solve(w-a,k).T@k-q


def run():
    dest=RUN/'ablation'
    meta=read(dest/'observations.csv')
    assert len(meta)==540 and all((dest/(r['group']+'.npz')).exists() for r in meta)
    bm={r['observation_id']:r for r in read(HERE/'results.csv') if r['method']=='bm'}
    rows=[]
    for m in meta:
        f=m['group']+'.npz';u=load(dest/f)
        t=load(HIDDEN/f);p=load(LEGAL/f)
        r=bm[m['observation_id']]
        chart=u['a'],u['k'],u['q']
        before=sym(inverse(chart,p['waves'][0,0]));after=sym(inverse(chart,p['target'][0]))
        pred=np.stack([chart[0]+chart[1]@solve(chart[2]+after+h,chart[1].T) for h in p['heldloads']])
        row=dict(**m,n=r['n'],k=r['k'],frequency_ghz=r['frequency_ghz'],length_mm=r['length_mm'],
                 bm_gn_s=r['gn_s'],bm_fit=r['end_fit'],add_fit=u['trace'][-1],initial_fit=u['trace'][0],
                 replay_y_pct=rel(after-before,u['delta_y']),replay_h_pct=rel(pred,u['held']))
        assert abs(float(r['initial_fit'])-u['trace'][0])<1e-7
        for key,yy,ww in [('initial',u['initial_y'],u['initial_h']),('add',u['delta_y'],u['held'])]:
            row.update({key+'_u_pct':rel(yy,t['u']),key+'_held_pct':rel(ww[0],t['held'][0,0]),
                        key+'_cross_pct':rel(ww[1],t['held'][0,1])})
        for metric in ('u_pct','held_pct','cross_pct'):
            row['bm_'+metric]=float(r[metric])
        rows.append(row)
    write(HERE/'ablation.csv',rows)
    summary=[]
    for key,a in grouped(rows,('n','frequency_ghz','length_mm','k')):
        assert len(a)==15
        cell=dict(**key,add_cap=sum(w['stop']=='cap' for w in a))
        win=np.ones(len(a),bool)
        for metric in ('u_pct','held_pct','cross_pct','fit'):
            for method in ('initial','add','bm'):
                cell[method+'_'+metric+'_med']=np.median(numeric(a,method+'_'+metric))
            better=numeric(a,'bm_'+metric)<numeric(a,'add_'+metric)
            cell['bm_better_'+metric]=sum(better)
            if metric!='fit':win&=better
        cell['bm_better_all']=sum(win)
        summary.append(cell)
    write(HERE/'ablation_summary.csv',summary)
    print('Scored',len(rows),'same-sign additive controls')

if __name__=='__main__':run()
