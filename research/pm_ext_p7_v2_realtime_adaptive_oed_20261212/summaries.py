"""Fixed-path information, score gates, and compute ledgers at their correct sampling units."""
from study import *
from io_utils import save,read
from stats_open import FIELDS
from collections import defaultdict
from itertools import product

def gm(vals):
    return np.exp(np.mean(np.log(vals)))
def timing(cost,session):
    rows=[]
    for backend in sorted(set(x['backend'] for x in cost)):
        # Backends are those of the initial full solve. Refinements have their own backend.
        for tag in ('classic','sparse','both'):
            items=[x for x in cost if not x['shared_input'] and x['backend']==backend and (tag=='both' or x['panel']==tag)]
            if not items:continue
            out=dict(backend=backend,panel=tag,distinct=len(items),
                     corrected=sum(t['corrected'] for t in items),
                     converged=sum(t['converged'] for t in items))
            for field in ('nfev','four_trials','mvp','setup_s','fit_s','predict_s','cpu_s','refine_cpu_s','audit_wall_s',
                          'audit_cpu_s','initial_audit_wall_s','initial_audit_cpu_s','audit_mvp','initial_audit_mvp'):
                vals=np.array([x[field] for x in items])
                out[field+'_median']=np.median(vals)
                out[field+'_max']=vals.max()
                out[field+'_sum']=vals.sum()
            for field in ('max_resid','kkt','model_step','model_drop_bound','audit_objective_rel','audit_max_resid',
                          'audit_train_rel','audit_h1_rel','audit_h2_rel','audit_kkt','audit_model_step','audit_model_drop_bound'):
                out[field+'_max']=max(x[field] for x in items)
            rows.append(out)
    assert sum(t['distinct'] for t in rows if t['panel']=='both')==696
    save(EV/'cost_totals.csv',rows)
    stats=[]
    for (b,k) in sorted(set((x['arm'],x['k']) for x in session)):
        subset=[r for r in session if r['arm']==b and r['k']==k]
        out=dict(arm=b,k=k,n=len(subset))
        for f in ('total_integration_s','stall_s','hidden_s','online_s','online_cpu_s','max_ms'):
            v=np.array([x[f] for x in subset])
            out.update({f+'_min':v.min(),f+'_median':np.median(v),f+'_max':v.max()})
        stats.append(out)
    save(EV/'time_totals.csv',stats)
def details():
    pairs=read(EV/'individual.csv')
    main=read(EV/'scores.csv')
    initial=read(EV/'initial_scores.csv')
    items={(x['target'],x['snr'],x['k'],x['arm']):x for x in main}
    before={(x['target'],x['snr'],x['k'],x['arm']):x for x in initial}
    first={(x['target'],x['snr'],x['k'],x['arm']):x for x in read(EV/'first_precision_scores.csv')}
    assert len(items)==len(before)==len(first)==816
    data=[]
    for r in pairs:
        tag,b,k,base,rk=r['panel'],r['arm'],r['k'],r['ref_arm'],r['ref_k']
        if rk!=24 or base!='empty' or b not in ('serial','serial_native','pipe','empty'):continue
        n,s=r['target'],r['snr']
        a=n,s,k,b
        u=items[a];v=items[n,s,rk,base]
        ini=before[a];ref=before[n,s,rk,base]
        gate={f:bool(u[f]<=1.05*v[f]) for f in FIELDS}
        gate['iou']=u['iou_30']-v['iou_30']>=-.02
        gate['convergence']=u['converged'] and v['converged']
        keys=['material','h1','h2','iou','convergence']
        cond=list(gate.values())
        assert all(cond)==r['pass5']
        data.append(dict(panel=tag,target=n,snr=s,k=k,arm=b,
              **dict(zip(keys,cond)),pass5=r['pass5'],failures=' '.join(x for x,y in zip(keys,cond) if not y),
              pass5_first_cap=bool(all(first[a][f]<=1.05*first[n,s,rk,base][f] for f in FIELDS)
                 and first[a]['iou_30']-first[n,s,rk,base]['iou_30']>=-.02 and
                 first[a]['converged'] and first[n,s,rk,base]['converged']),
              pass5_initial=bool(all(ini[f]<=1.05*ref[f] for f in FIELDS) and ini['iou_30']-ref['iou_30']>=-.02 and
                 ini['converged'] and ref['converged']),**{f+'_ratio':u[f]/v[f] for f in FIELDS},
              iou_delta=u['iou_30']-v['iou_30']))
    save(EV/'gate_detail.csv',data)
    tally=[]
    for tag,k,b in sorted({(r['panel'],r['k'],r['arm']) for r in data}):
        group=[r for r in data if (r['panel'],r['k'],r['arm'])==(tag,k,b)]
        assert len(group)==12
        for s in (70,80,'both'):
            h=[r for r in group if s=='both' or r['snr']==s]
            a=dict(panel=tag,arm=b,k=k,snr=s)
            for field in (*keys,'pass5','pass5_initial','pass5_first_cap'):
                a[field]=sum(all(r[field] for r in h if r['target']==n) for n in sorted({r['target'] for r in h}))
            for f in FIELDS:a[f+'_ratio']=gm([r[f+'_ratio'] for r in h])
            a['iou_delta']=np.mean([r['iou_delta'] for r in h])
            tally.append(a)
    save(EV/'gate_counts.csv',tally)
    local=[]
    for b,k in sorted({(r['arm'],r['k']) for r in main}):
        for s in (70,80,'both'):
            h=[r for r in main if r['arm']==b and r['panel']=='sparse' and r['k']==k and (s=='both' or r['snr']==s)]
            d=dict(arm=b,k=k,snr=s,n=len(h))
            for f in ('n_anomalies','all_detected','missed','unassigned_peaks'):
                d[f]=int(sum(r[f] for r in h))
            for f in ('core_ratio','core_relative_l2','fpr','fdp','peak_error','centroid_error','volume_ratio_30',
                      'tpr','inside_rel_l2_30','bg_rms_30','iou_30','rel_l2','fine_rel_l2'):
                d[f+'_median']=np.median([r[f] for r in h])
                d[f+'_mean']=np.mean([r[f] for r in h])
            local.append(d)
    save(EV/'sparse_summary.csv',local)
def info():
    phi=read(EV/'truth_information.csv')
    margins=read(EV/'latency_margins.csv')
    transfer=read(EV/'transferred_codes.csv')
    z={(r['hardware'],r['target'],r['snr'],r['k'],r['arm']):r for r in phi}
    results=[]
    for tag,hardware,k,b in sorted(set((r['panel'],r['hardware'],r['k'],r['arm']) for r in phi)):
        def match(r):return (r['panel'],r['hardware'],r['k'],r['arm'])==(tag,hardware,k,b)
        h=[r for r in phi if match(r)]
        assert len(h)==12
        row=dict(panel=tag,hardware=hardware,k=k,arm=b,paths=len(h),net_positive=sum(r['net_delta']>1.e-9 for r in h),
                 path_positive=sum(r['path_delta']>1.e-9 for r in h))
        for f in ('phi','phi_static','time_loss','path_delta','net_delta','common_codes','common_prefix_included','coverage_full','coverage_prefix'):
            arr=[r[f] for r in h]
            row[f+'_mean']=np.mean(arr)
            row[f+'_min']=min(arr)
            row[f+'_max']=max(arr)
        m=[r for r in margins if match(r)]
        if m:
            t=[r['end_to_end_threshold_ms'] for r in m if r['feasible']]
            assert len(m)==12
            row['n_feasible']=len(t)
            row['threshold_median_if_feasible_ms']=np.median(t) if t else ''
            for w in (15,27.7,492):row['positive_at_'+str(w)+'ms']=sum(x>w for x in t)
        if k==24:
            v=[r for r in transfer if match(r) and r['target']!=r['policy_from']]
            if v:
                assert len(v)==60
                row.update(mean_advantage_vs_transfers=np.mean([r['own_minus_peer'] for r in v]),
                     better_than_peer=sum(r['own_minus_peer']>1e-9 for r in v),
                     peer_shared_tail=np.mean([r['overlap'] for r in v]))
            row['net_vs_fixed_uniform']=np.mean([r['phi']-z[hardware,r['target'],r['snr'],k,'uniform']['phi'] for r in h])
            row['zero_vs_fixed_uniform']=np.mean([r['phi_zero']-z[hardware,r['target'],r['snr'],k,'uniform']['phi'] for r in h])
        results.append(row)
    save(EV/'information_summary.csv',results)
def main():
    timing(read(EV/'solver_receipts.csv'),read(EV/'acquisitions.csv'))
    details();info()
    print('Aggregated physical time, solver costs, compression gates, localization and information.')
if __name__=='__main__':main()
