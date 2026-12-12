"""Offline descriptive sensitivity by material. Both noise levels are kept together."""
import csv, statistics as st, json
from pathlib import Path
Z=Path(__file__).resolve().parent/'evidence'
def outcome(row,k):
    if k=='worst_gate':
        return max(float(row['h1_sigma'])/9,float(row['h2_sigma'])/12)
    return float(row[k])
def save(name,rows):
    with (Z/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main():
    seal=json.loads((Z/'seal.json').read_text())
    assert seal['complete'] and seal['jobs']==125 and seal['forecasts']==375
    with (Z/'scores.csv').open() as f:
        d={(r['group'],r['target'],r['arm'],r['snr']):r for r in csv.DictReader(f)
           if r['stage']==seal['decision']['primary'] and r['arm'] in ('A','C','P','L')}
    assert len(d)==2*6*4*2
    paired=[];stat=[]
    for g in ('old','new'):
        names=sorted({n for group,n,_,_ in d if group==g})
        assert len(names)==6
        for base in ('L','C','P'):
            for key in ('native_l2','rel_l2','native_iou','iou_30','h1_sigma','h2_sigma','worst_gate','charged_s'):
                diff=[]
                for n in names:
                    sign=1 if key.endswith('iou') or key=='iou_30' else -1
                    a,b=[sign*(outcome(d[g,n,'A',s],key)-outcome(d[g,n,base,s],key)) for s in ('70','80')]
                    v=(a+b)/2
                    diff.append(v)
                    paired.append(dict(group=g,base=base,metric=key,target=n,gain70=a,gain80=b,gain=v,
                                       both_positive=int(min(a,b)>0)))
                rest=[st.mean(diff[:i]+diff[i+1:]) for i in range(len(names))]
                stat.append(dict(group=g,base=base,metric=key,mean_gain=st.mean(diff),median_gain=st.median(diff),
                                 wins=sum(v>0 for v in diff),both_levels=sum(r['both_positive'] for r in paired[-6:]),
                                 drop_one_min=min(rest),drop_one_max=max(rest),
                                 least_gain_without=names[rest.index(min(rest))],most_gain_without=names[rest.index(max(rest))]))
    save('material_pairs.csv',paired);save('omit_one.csv',stat)
if __name__=='__main__':main()
