"""Precompute the conditional probabilities in double precision. Page has no external data request."""
import json,csv,math
from pathlib import Path
from scipy.special import ndtr
D=Path(__file__).resolve().parent;E=D/'evidence'
def main():
    group={}
    for g in ('cavity','open'):
        for r in csv.DictReader((E/(g+'_noise.csv')).open()):
            key=f"{g}.{r['group']}.{r['snr']}"
            entries=group.setdefault(key,{}).setdefault(r['contrast'],[])
            def values(w):
                m,s=map(float,(r[w+'_mean'],r[w+'_sd']))
                x=[float(m>0)]+[float(ndtr(m/(s*i/20.))) if s else 0. for i in range(1,81)]
                assert abs(x[20]-float(r[w+'_prob']))<1.e-12
                return x
            entries.append([r['target'],values('h1'),values('h2'),r['h1_win']=='True',r['h2_win']=='True'])
    assert len(group)==10 and all(len(v)==6 for o in group.values() for v in o.values())
    for g in ('cavity','open'):
        for r in csv.DictReader((E/(g+'_counts.csv')).open()):
            for j,k in enumerate(('h1_prob','h2_prob','joint')):
                points=group[g+'.'+r['group']+'.'+r['snr']][r['contrast']]
                q=math.prod((t[1][20],t[2][20],t[1][20]*t[2][20])[j] for t in points)
                assert abs(q-float(r[k+'_n6']))<1e-12
    text=(D/'noise.template.html').read_text().replace('__NOISE__',json.dumps(group,separators=(',',':'),allow_nan=False))
    (D/'sensitivity.html').write_text(text)
if __name__=='__main__':main()
