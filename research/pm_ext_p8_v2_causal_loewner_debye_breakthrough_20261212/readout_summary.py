"""Paired changes for all native and offline interface predictions. No selection or refit."""
from score_b import CASES,METHODS,read,write,OUT
import numpy as np
def main():
    source=read(OUT/'b_readout.csv')
    rows={(r['case'],r['method']):r for r in source}
    main=read(OUT/'b_scores.csv')+read(OUT/'cone_scores.csv')
    raw={(r['case'],r['method']):r for r in main}
    assert len(rows)==len(source)==len(raw)==48
    report=[]
    for m in METHODS+('cone_JTV',):
        for g in ('h2_sigma','h12_sigma','h2_clean_sigma','h12_clean_sigma'):
            native=np.array([float(raw[c,m][g]) for c in CASES])
            re=np.array([float(rows[c,m][g]) for c in CASES])
            np.testing.assert_allclose([float(rows[c,m]['native_'+g]) for c in CASES],native,rtol=1.e-10,atol=1.e-10)
            np.testing.assert_allclose([float(rows[c,m]['ratio_'+g]) for c in CASES],re/native,rtol=1.e-10)
            conf=[re[i]<min(float(rows[c,b][g]) for b in METHODS[:2]) for i,c in enumerate(CASES)]
            combined=[conf[i] and float(raw[c,m]['h1_sigma'])<min(float(raw[c,b]['h1_sigma']) for b in METHODS[:2]) for i,c in enumerate(CASES)]
            d=dict(method=m,group=g,n=len(re),native_median=np.median(native),readout_median=np.median(re),
                median_ratio=np.median(re/native),improved=int(sum(re<native)),min_ratio=min(re/native),
                max_ratio=max(re/native),worst_ratio_case=CASES[np.argmax(re/native)])
            if m not in METHODS[:2]:
                d.update(wins=sum(conf),double_vs_both=sum(combined) if g=='h2_sigma' else '')
            report.append(d)
            if g in ('h2_sigma','h12_sigma'):
                print(m,g,*(round(float(d[k]),4) for k in ('native_median','readout_median','median_ratio','improved','min_ratio','max_ratio')),d.get('wins','-'),d.get('double_vs_both','-'))
    write('b_readout_summary.csv',report)
if __name__=='__main__':main()
