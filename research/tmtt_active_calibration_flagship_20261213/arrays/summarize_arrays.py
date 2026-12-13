"""Tabulate the fixed cells with each original synthetic circuit counted once."""
from array_paths import *
from collections import defaultdict
from itertools import product


def grouped(rows,keys):
    collections=defaultdict(list)
    for r in rows:collections[tuple(r[k] for k in keys)].append(r)
    for key,values in collections.items():
        yield dict(zip(keys,key)),sorted(values,key=lambda r:int(r.get('dut',0)))


def numeric(rows,key):
    return np.array([float(r[key]) for r in rows if r.get(key,'')!=''])


def summary(rows):
    a=dict(N=len(rows),failed=sum(r['status']!='finite' for r in rows),
           passed=int(sum(numeric(rows,'pass_joint'))),gn_cap=sum(r['stop']=='cap' for r in rows),
           r2_cap=sum(r['r2_stop']=='cap' for r in rows),r4_cap=sum(r['r4_stop']=='cap' for r in rows))
    for key in ('u_pct','held_pct','cross_pct','q_pct','raw_u_pct','raw_held_pct','raw_cross_pct',
                'known_frame_pct','assume_shared_pct','delta_wave_rms','parent_snr_db','pair_snr_db','drift_fraction',
                'matched_db','train_pct','frame_cond','inverse_cond','max_standard_cond','defect','label_count',
                'lsmr_condition','bound_gap','dual_second','binary_regret','elapsed_s','cpu_s','solve_s','sign_s','gn_s'):
        x=numeric(rows,key)
        if not len(x):continue
        a[key+'_med']=np.median(x)
        if key in ('u_pct','held_pct','cross_pct','q_pct','train_pct','frame_cond','defect','binary_regret'):
            a[key+'_max']=np.max(x)
    if rows[0]['method']=='bm':
        for k in ('strict','full_match','exact_opt','component_match'):
            a[k+'_count']=int(sum(numeric(rows,k)))
        a['matched_labels_count']=sum(r['label_count']==r['n'] for r in rows)
    return a


def aggregate(rows,keys,expected):
    answers=[]
    for key,a in grouped(rows,keys):
        assert len(a)==len(set(r['dut'] for r in a))==expected
        answers.append(dict(**key,**summary(a)))
    return answers


def tolerances(rows):
    out=[]
    keys=('n','k','condition','method','dut')
    for key,items in grouped(rows,keys):
        ordered=sorted(items,key=lambda r:float(r['ff']))
        assert len(ordered)==8
        good=[];first=''
        for r in ordered:
            if not int(r['pass_joint']):
                first=r['ff'];break
            good.append(r)
        out.append(dict(**key,baseline_pass=int(bool(good)),max_consecutive_ff=good[-1]['ff'] if good else '',
                        first_failure_ff=first,through_endpoint=int(len(good)==len(ordered)),
                        total_passes=sum(int(r['pass_joint']) for r in ordered)))
    write(HERE/'tolerances.csv',out)


def run():
    x=read(HERE/'results.csv')
    main=[r for r in x if r['condition']=='nominal']
    control=[r for r in main if r['frequency_ghz']=='6' and r['length_mm']=='4' and int(r['dut'])%3==0]
    assert len(main)==1080 and len(control)==40
    leakage=[r for r in x if r['condition'] in ('shared','moved')]
    faults=[r for r in x if r['condition'] in ('single','double','dispersed')]
    for z in control:
        for mode in ('shared','moved'):leakage.append(dict(z,condition=mode))
        for mode,report in product(('single','double'),('known','stale')):
            faults.append(dict(z,condition=mode,report=report))
    write(HERE/'nominal.csv',aggregate(main,('n','frequency_ghz','length_mm','k','method'),15))
    write(HERE/'crosstalk.csv',aggregate(leakage,('n','condition','ff','k','method'),5))
    write(HERE/'faults.csv',aggregate(faults,('n','condition','faults','report','k','method','components'),5))
    tolerances(leakage)
    pairs=[]
    for key,rows in grouped(main,('n','frequency_ghz','length_mm')):
        sel={(r['dut'],r['method'],r['k']):r for r in rows}
        row=dict(key)
        for k,method in product(('1','2'),('native','bm')):
            for measure in ('u_pct','held_pct','cross_pct'):
                keys=([('k'+k+'_bm_vs_native_',('bm',k),('native',k))] if method=='bm' else [])
                if k=='2':keys.append((method+'_6_vs_5_', (method,'2'),(method,'1')))
                for title,first,second in keys:
                    diffs=np.array([float(sel[str(d),*first][measure])-float(sel[str(d),*second][measure])
                                    for d in range(15)])
                    row[title+measure+'_improved']=int(sum(diffs<0))
                    row[title+measure+'_change_pp']=np.median(diffs)
        pairs.append(row)
    write(HERE/'paired.csv',pairs)
    times=[]
    for key,rows in grouped(x,('n','method')):
        t=dict(**key,conditions=len(rows),failed=sum(r['status']!='finite' for r in rows))
        for k in ('elapsed_s','solve_s','cpu_s','sign_s','gn_s'):
            a=numeric(rows,k)
            if len(a):t.update({k+'_med_ms':np.median(a)*1000,k+'_p95_ms':np.quantile(a,.95)*1000,k+'_total_s':sum(a)})
        times.append(t)
    write(HERE/'time.csv',times)
    hp=read(HERE/'p3v2_600.csv')
    old=[]
    for key,rows in grouped(hp,('graph',)):
        old.append(dict(**key,N=len(rows),strict=sum(r['sdp']=='strict' for r in rows),
                  nontight=sum(r['sdp']=='nontight' for r in rows),tied=sum(r['sdp']=='tied' for r in rows),
                  bm_opt=int(sum(numeric(rows,'bm_opt'))),old_opt=int(sum(numeric(rows,'old_opt'))),
                  wrong_strict=sum(r['sdp']=='strict' and r['bm_global']=='0' for r in rows)))
    write(HERE/'p3v2_summary.csv',old)
    print(len(main),'nominal arms,',len(leakage),'leakage and',len(faults),'fault rows including common baselines')


if __name__=='__main__':run()
