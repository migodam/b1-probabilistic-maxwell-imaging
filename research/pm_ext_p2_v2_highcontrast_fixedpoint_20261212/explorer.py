"""Small self-contained graph of exact analytic formulas and measured matrix powers."""
from pathlib import Path
import csv,json
import numpy as np
D=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(D/'wave'))
from phase import matrices
def main():
    out={}
    with (D/'results/damping.csv').open() as f:
        for row in csv.DictReader(f):
            if row['design'] not in ('open','matched','radius','joint'):continue
            q=int(row['q']);x=int(row['chi'])
            y=complex(float(row['re']),float(row['im']))
            a,g=matrices(q,np.array([y]))
            t=x/(1+.6*x)*(g[0]+.6*np.eye(4))
            p=np.eye(4)
            amp=[]
            for _ in range(49):
                amp.append(float(np.linalg.norm(p,2)));p=p@t
            assert np.isclose(max(amp),float(row['peak']),rtol=1e-8)
            assert np.isclose(amp[-1],float(row['end']),rtol=1e-8)
            key=f'{q}_{x}'
            out.setdefault(key,{})[row['design']]=dict(amp=amp,**{k:float(row[k]) for k in ['re','im','rho','width','normG','peak','score']})
    assert len(out)==55 and all(len(v)==4 for v in out.values())
    s=(D/'explorer_template.in').read_text().replace('/*DATA*/{}',json.dumps(out,separators=(',',':'),allow_nan=False))
    (D/'explorer.html').write_text(s)
    print('embedded',len(out)*4,'traces of 49 matrix norms')
if __name__=='__main__':main()
