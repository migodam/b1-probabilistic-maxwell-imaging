"""Descriptive sensitivity to removing one material from the fixed L3 summaries.

No optimizer, model selection, or retraining. Each recorded prediction is fixed.
"""
from pathlib import Path
from statistics import median
import csv


def main():
    folder = Path(__file__).resolve().parent/'evidence'/'L3'
    with (folder/'by_object.csv').open(newline='') as src:
        records = list(csv.DictReader(src))
    output = []
    for g in sorted({r['geometry'] for r in records}):
        table = {(r['object'],r['method']):r for r in records if r['geometry']==g}
        specimens = sorted({o for o,m in table})
        assert len(specimens)==6
        for test in sorted({m for o,m in table}):
            for base in ('dbim','exact'):
                if test==base: continue
                for omit in specimens:
                    row = dict(geometry=g,test=test,base=base,omitted=omit,n=5)
                    for key in ('error_weak_over_truth','h1_clean_norm','h2_clean_norm','rel_l2'):
                        vals = [median(float(table[o,m][key]) for o in specimens if o!=omit)
                                for m in (test,base)]
                        row[key+'_test'],row[key+'_base'] = vals
                        row[key+'_difference'] = vals[0]-vals[1]
                    row['weak_h1_h2_lower'] = all(row[k+'_difference']<0 for k in
                          ('error_weak_over_truth','h1_clean_norm','h2_clean_norm'))
                    output.append(row)
    with (folder/'omit_one.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=output[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__': main()
