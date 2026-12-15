"""Stage 3. Offline performance, archive links and same-design grid differences."""
from common_em import *
from numpy.linalg import solve,norm
from collections import defaultdict
import argparse,itertools
I=np.eye(2)


def rel(x,y):return 100*norm(x-y)/max(1e-30,norm(y))


def yf(S):return solve(I+S,I-S)


def action(M,Z):
    return solve((M[2:,:2]@Z+M[2:,2:]).T,(M[:2,:2]@Z+M[:2,2:]).T).T


def serial_shunt(u,z):return np.linalg.inv(np.linalg.inv(u)+z*I)


def row(endpoint,record,actual,d):
    get=lambda k:endpoint[record['prefix']+k]
    U=yf(actual['bare']);S=actual['bare'];m=get('M');est=get('U')
    rel_h={name+'_pct':rel(get(name),actual[name]) for name in EXT}
    w=d[record['view']]
    base=solve(m[:2,:2]-w[0]@m[2:,:2],w[0]@m[2:,2:]-m[:2,2:])
    delta=serial_shunt(est,d['zb'])-serial_shunt(est,d['za'])
    rr=action(m,base+delta)
    uh=serial_shunt(est+d['extra_q'],d['za'])-serial_shunt(est,d['za'])
    check=max(rel(action(m,base+d['extra_p']),get('hold_p')),
        rel(action(m,base+uh),get('hold_q')),rel(yf(get('S')),est))
    assert check<1.e-4
    return dict(**record,y_pct=rel(est,U),s_pct=rel(get('S'),S),
                **rel_h,series_pct=rel(rr,w[5]),replay_pct=check,
                bare_sigma=np.linalg.norm(S,2),bare_s21_db=20*np.log10(abs(S[1,0])),
                matched_feed_s21_db=20*np.log10(abs(actual['feed'][1,0])),
                raw_s21_db=20*np.log10(abs(w[0,1,0])),bare_passivity=np.linalg.eigvalsh((U+U.conj().T)/2)[0],
                true_series_ratio=norm(w[-1]-w[0])/norm(w[0]))


def collect(grids=PRIMARY,frequencies=FREQ,write=True):
    results=[];ids=[];timings=[];fields=[];changes=[]
    names=[case(g,f,b) for g,f,b in itertools.product(grids,frequencies,CONFIG)]
    for name in names:
        if not (END/(name+'.npz')).exists() or len(read_csv(END/(name+'.csv')))!=6:
            raise RuntimeError('All selected predictions must be sealed first')
    for g,f in itertools.product(grids,frequencies):
        name=case(g,f,'log')
        jobs=read_csv(RUN/(name+'.csv'));fields.extend(jobs)
        timings.extend(read_csv(RUN/(name+'_timing.csv')))
        assert len(jobs)==36
        levels={r['layout']:float(r['leak_max']) for r in jobs if r['state']=='isolation'}
        for board in CONFIG:
            name=case(g,f,board)
            d=load(LEGAL/(name+'.npz'))
            actual=load(TRUTH/(name+'.npz'))
            pred=load(END/(name+'.npz'))
            for view in ('clean','noisy'):
                ids.append(dict(dataset='paper_c_em3d_20261215',object_id='shielded_pair_01',
                     observation_id=name+'__'+view,version='yee_integral_v1',
                     path='legal/'+name+'.npz',parent_or_note=f'同一合成屏蔽微带设计，{g}，{f:g} GHz，{board}，{view}。'))
            for r in read_csv(END/(name+'.csv')):
                item=row(pred,r,actual,d)
                leakage=levels['slot' if board=='slot' else 'wall']
                item.update(leak_max=leakage,leak_max_db=20*np.log10(leakage) if leakage>0 else '')
                results.append(item)
            i=list(grids).index(g)
            if i>0:
                prev=case(grids[i-1],f,board)
                a0=load(TRUTH/(prev+'.npz'));d0=load(LEGAL/(prev+'.npz'))
                e0=load(END/(prev+'.npz'))
                changes.append(dict(start=grids[i-1],end=g,frequency_ghz=f,layout=board,
                  anchors_pct=rel(d0['clean'][:5],d['clean'][:5]),
                  series_wave_pct=rel(d0['clean'][5],d['clean'][5]),
                  bare_s_pct=rel(a0['bare'],actual['bare']),bare_y_pct=rel(yf(a0['bare']),yf(actual['bare'])),
                  hold_p_pct=rel(a0['hold_p'],actual['hold_p']),hold_q_pct=rel(a0['hold_q'],actual['hold_q']),
                  estimate_y_pct=rel(e0['clean_multi_U'],pred['clean_multi_U'])))
    if write:
        save_csv(TABLES/'results.csv',results);save_csv(TABLES/'OBSERVATIONS.csv',ids)
        save_csv(TABLES/'batch_timing.csv',timings);save_csv(TABLES/'field_index.csv',fields)
        save_csv(TABLES/'grid_changes.csv',changes)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--grid',nargs='+',choices=tuple(GRIDS),default=PRIMARY)
    args=p.parse_args()
    for r in collect(grids=args.grid,write=not args.preview):
        if r['method']=='multi' and r['view']=='clean':
            print(r['observation_id'],r['root_status'],*[f'{float(r[k]):.5g}' for k in
                    ('fit_pct','y_pct','s_pct','hold_p_pct','hold_q_pct','series_pct','leak_max')])
