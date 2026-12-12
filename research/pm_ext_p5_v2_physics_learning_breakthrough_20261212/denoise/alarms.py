"""Report failures and false reassurance for the frozen online alarm. No threshold search."""
from pathlib import Path
import csv,json
E=Path(__file__).resolve().parent/'evidence'
def read(k):
    with (E/f'{k}.csv').open() as f:return list(csv.DictReader(f))
def save(k,rows):
    with (E/f'{k}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main():
    seal=json.loads((E/'seal.json').read_text())
    assert seal['complete'] and json.loads((E/'parent_seal.json').read_text())['complete']
    limits=seal['lock']['thresholds']
    air={(r['target'],r['snr']):r for r in read('air') if r['stage']=='U'}
    records=[]; waves=[]
    for r in read('scores')+read('pressure'):
        if r['stage']!='U' or r['arm']!='A':continue
        g=r['group'];stress=g=='stress';t=r['target'];db=r['snr']
        p=float(r['peak_x' if stress else 'decision_peak']);fit=float(r['fit_sigma'])
        triggered=fit>limits['fit'] or p>=limits['alarm']
        assert int(r['alert'])==int(triggered)
        h1=float(r['h1' if stress else 'h1_sigma']);h2=float(r['h2' if stress else 'h2_sigma'])
        failed=(h1>limits['h1'] or h2>limits['h2'])
        assert int(r['waves'])==1-int(failed)
        l2=float(r['fine' if stress else 'native_l2'])
        iou=float(r['iou' if stress else 'native_iou'])
        miss=l2>limits['relative'] or iou<limits['repeat_iou']
        if not stress:assert int(r['fine4'])==1-int(failed or miss)
        empty=air.get((t,db),{})
        records.append(dict(group=g,target=t,snr=db,fit_sigma=fit,peak12=p,fit_alarm=int(fit>limits['fit']),
            peak_alarm=int(p>=limits['alarm']),alarm=int(triggered),h1=h1,h2=h2,native_l2=l2,native_iou=iou,
            missed_wave=int(failed and not triggered),missed_material=int(miss and not triggered),
            wave_failure=int(failed),material_failure=int(miss),either=int(failed or miss),
            waves_pass_bad_material=int(not failed and miss),
            strict_air_n=empty.get('strict_air_n',''),strict_air_fill=empty.get('strict_air_fill',''),
            strict_air_ratio=empty.get('strict_air_ratio','')))
    assert len(records)==53
    for g in ('old','new','offset','shift','stress'):
        for db in ('70','80'):
            q=[r for r in records if r['group']==g and r['snr']==db]
            if not q:continue
            assert len({r['target'] for r in q})==len(q)==(5 if g=='stress' else 6)
            for field in ('wave_failure','material_failure','either'):
                m=dict(group=g,snr=db,flag_for=field,n=len(q),alarm=sum(r['alarm'] for r in q),
                       adverse=sum(r[field] for r in q))
                for a,b,k in [(1,1,'caught'),(0,1,'missed'),(1,0,'false_positive'),(0,0,'correct_negative')]:
                    m[k]=sum(r['alarm']==a and r[field]==b for r in q)
                m['waves_pass_bad_material']=sum(r['waves_pass_bad_material'] for r in q)
                assert m['adverse']==m['missed']+m['caught'] and m['alarm']==m['caught']+m['false_positive']
                waves.append(m)
    save('alarm_cases',records);save('alarm_counts',waves)
    print('Verified fixed alarm for',len(records),'paired conditions,',len(waves),'group tables')
if __name__=='__main__':main()
