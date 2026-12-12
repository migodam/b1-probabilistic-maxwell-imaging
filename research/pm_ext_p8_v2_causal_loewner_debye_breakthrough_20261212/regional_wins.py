"""Secondary success counts for interiors, background and special regions."""
from score_b import FIELDS,CASES,METHODS,OUT,read,write

def main():
    ps=read(OUT/'b_parameters.csv')+read(OUT/'cone_parameters.csv')
    maps={(r['case'],r['method'],r['model'],r['field']):r for r in ps}
    assert len(maps)==len(ps)
    ep=read(OUT/'b_wins.csv')+read(OUT/'cone_wins.csv')
    rows=[]
    for method,model in [('debye_L2','fixed'), ('debye_JTV','fixed'), ('multi_JTV','two'), ('cone_JTV','cone')]:
        for case in CASES:
            w,=[r for r in ep if (r['case'],r['method'],r['rival'])==(case,method,'both')]
            row=dict(case=case,method=method,model=model,wave_pair=int(w['double']),primary=int(w['joint']))
            for k in ['rel16','rel32','interior','roi_rmse','bg_rms']:
                def val(m,f):
                    return float(maps[case,m,model,f][k])
                for f in FIELDS:
                    base=min(val(m,f) for m in METHODS[:2])
                    row[k+'_'+f+'_ratio']=val(method,f)/base
                row[k+'_wins']=int(all(row[k+'_'+f+'_ratio']<1 for f in FIELDS))
            assert row['primary']==int(row['rel16_wins'] and row['wave_pair'])
            row['primary_interior_roi']=row['primary']*row['interior_wins']*row['roi_rmse_wins']
            rows.append(row)
        print(method,[r['case'] for r in rows if r['method']==method and r['primary_interior_roi']])
    write('b_regional.csv',rows)
if __name__=='__main__':main()
