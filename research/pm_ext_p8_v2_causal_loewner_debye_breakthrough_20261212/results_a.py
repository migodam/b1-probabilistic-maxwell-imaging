"""Aggregate locked A results without counting paired variants as independent loads."""
from score_a import *
from collections import Counter
def main():
    scores=read('a_scores.csv')
    match=read('a_match.csv')
    detail=read('a_matches_detail.csv')
    scatter=read('a_scatter.csv')
    clean={r['token']:r for r in read('a_observations.csv') if r['mode']=='clean'}
    fit=read('a_fit_times.csv')
    interval=read('a_intervals.csv')
    outcome=[]
    for m in METHODS:
        for name in NAMES:
            terms=[x for x in scores if x['object']==name and x['method']==m]
            a=next(x for x in terms if x['mode']=='clean')
            b=next(x for x in scatter if x['method']==m and x['object']==name)
            row=dict(object=name,panel=a['panel'],method=m,nominal_pct=a['dense_pct'],scatter=b['scatter'],bias=b['bias'],
                     thermal_max=max(float(x['dense_pct']) for x in terms if x['mode']=='clean' or x['mode'].startswith('thermal')),
                     faults_max=max(float(x['dense_pct']) for x in terms if x['mode'] not in ('clean','thermal1','thermal2','thermal3')),
                     all_max=max(float(x['dense_pct']) for x in terms))
            if m in ('minimal','robust'):
                ij=[float(x['upper']) for x in interval if x['method']==m and x['object']==name]
                assert len(ij)==8
                row['all_upper']=max(ij)
            outcome.append(row)
    store('a_by_load.csv',outcome)
    for m in METHODS:
        print(m)
        for panel in ('old','blind','all'):
            terms=[x for x in outcome if x['method']==m and (x['panel']==panel or panel=='all')]
            by=[float(x['scatter']) for x in terms]
            print(panel,np.round([np.median(by),max(by)],4),end=' ')
            for tag in ['nominal_pct','thermal_max','faults_max','all_max']:
                v=np.array([float(x[tag]) for x in terms])
                print((int((v<=5.).sum()),round(float(v.max()),3),terms[v.argmax()]['object']),end=' ')
            print()
    methods=[]
    for k in MODES+['all']:
        for m in METHODS[2:]:
            r=[x for x in match if x['method']==m and (k=='all' or x['mode']==k)]
            groups=[x for x in detail if x['side']=='physical' and x['method']==m and (k=='all' or x['mode']==k) and x['match']=='1']
            upper=[float(x['upper']) for x in interval if x['method']==m and (k=='all' or x['mode']==k)]
            f=[x for x in scores if x['method']==m and (k=='all' or x['mode']==k)]
            record=dict(mode=k,method=m,n=len(f),**{t:sum(int(x[t]) for x in r) for t in ['actual','estimated','hits_quarter','extra_quarter','missed_quarter','hits_full']},
              max_match_error=max((float(x['error']) for x in groups),default=''),
              upper=max(upper) if len(upper)==len(f) else '',pre_pr=sum(int(x['pre_pr']) for x in f),
              corrected_better=sum(float(x['pre_dense_pct'])>float(x['dense_pct'])+1e-8 for x in f),
              corrected_worse=sum(float(x['pre_dense_pct'])+1e-8<float(x['dense_pct']) for x in f))
            methods.append(record)
            if k=='clean' or (k=='all' and m=='robust'):print(record)
    store('a_mechanism.csv',methods)
    for k in ('clean','jump1','jump2','shift','spike'):
        sub=[r for r in scores if r['mode']==k and r['method']=='robust']
        print(k,[(l,sum(int(x[l]) for x in sub)) for l in ['spins','omitted','spotted','extra','hit_shift','bad_chart']])
    print('pruning')
    for x in [r for r in fit if r['id'] in clean]:
        meta=json.loads((RUN/'predictions'/(x['id']+'.json')).read_text())['fit']
        selected=meta['candidates'][meta['selected']['minimal']]
        if selected['pruned']:print('used',clean[x['id']]['object'])
    print('nominal costing')
    for n in ['2','4']:
        z=[r for r in fit if r['n']==n and r['id'] in clean]
        print(n,[(k,round(np.median([float(x[k]) for x in z]),3)) for k in ['local_s','band_extra_s','v1_search_s','minimal_search_s','registration_s','through_npz_s','through_npz_cpu_s']])
if __name__=='__main__':main()
