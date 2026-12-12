"""Exact counts and scalar bounds. No input arrays or experimental outputs are read."""
import csv,math
from fractions import Fraction
from pathlib import Path

def values():
    n=24**3
    n0=12**3
    modes,probes,freq=16,2,4
    per=modes*(modes+1)
    hidden=2*modes*probes
    fit=freq*per
    allwaves=(freq+1)*per+freq*hidden
    assert (fit,allwaves)==(1088,1616)
    for tag,D,m in [('coarse_fit',n0,fit),('coarse_all',n0,allwaves),
                ('fine_fit',n,fit),('fine_all',n,allwaves),('fine_means_all',n,allwaves+n0),
                ('phases_fit',n,fit+23**3),('phases_all',n,allwaves+23**3)]:
        k=D-m
        assert k>0
        yield dict(setting=tag,unknowns=D,max_coordinates=m,min_saturated=k,
                   linfty_lower=2.75,rel_l2_lower=math.sqrt(k/(D+k)),iou_upper=1-k/(2*D))
def need(n):
    # Necessary measurement counts. Only full, reciprocal 16-port data at fit frequencies.
    t=Fraction(3,10)**2
    r=math.ceil(n*(1-2*t)/(1-t))
    i=math.ceil(n*Fraction(2,5))
    return dict(n=n,relative=r,overlap=i,frequencies_l2=math.ceil(r/272),frequencies_iou=math.ceil(i/272))
if __name__=='__main__':
    root=Path(__file__).parent/'evidence'
    root.mkdir(exist_ok=True)
    for name,rows in [('information',list(values())),('necessary',[need(12**3),need(24**3)])]:
        with (root/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
