"""Continuous geometry and local projections from the frozen formulas. No measured arrays."""
from math import pi, sqrt, gamma, hypot, dist, cos, acos, atan
from pathlib import Path
from itertools import combinations
import csv, json

HERE=Path(__file__).resolve().parent

def bounds():
    rows=[]
    cfg=json.loads((HERE/'freeze.json').read_text())
    def add(radius,host,phase,bound='exact',overlap=None,gap=None,overlap_type=None):
        item=cfg['items'][len(rows)]
        xyz_max=1.018*radius+.038
        assert xyz_max<.625 and 0<phase<host
        if overlap is not None:
            assert gap>0 and overlap>0 and overlap_type in ('exact','lower')
        rows.append(dict(material=item['name'],short_zh=item['short_zh'],r_outer_max=radius,
            extent_max=xyz_max,outer_volume_upper=host,phase_volume_lower=phase,
            volume_fraction_lower=phase/host,volume_fraction_type=bound,
            projected_overlap_area=overlap,projection_bound=overlap_type,
            axis_w_min_gap=gap,gap_over_voxel_min=gap*.976*24/1.25 if gap else None,
            gap_over_voxel_max=gap*1.018*24/1.25 if gap else None))

    root=(-.028,-.024,-.021)
    ends=[(-.290,-.115,.095),(.206,-.202,-.127),(.087,.291,.180)]
    lens=[dist(root,end) for end in ends]
    inner,outer=.104,.157
    start=.180
    assert min(lens)>start>=inner
    for i,j in combinations(range(3),2):
        ca=(lens[i]**2+lens[j]**2-dist(ends[i],ends[j])**2)/(2*lens[i]*lens[j])
        assert acos(ca)>2*atan(inner/start)
    add(max(hypot(*p) for p in [root,*ends])+outer,
        pi*outer**2*(sum(lens)+4*outer/3),
        pi*inner**2*(sum(lens)-3*start+10*inner/3),'lower')

    shift=max(hypot(*p) for p in [(-.090,.050),(.080,.073),(.010,-.088),(-.096,.013),(.071,.076)])
    add(hypot(.296,shift+.218),4*.296*.218*.202,4*.245*.157*.141)

    u0=.302*sqrt(1-sqrt(.107/.151))
    assert 0<u0<.251 and .151<.161
    add(hypot(.302,.151+.161),4*.302*pi*.161**2,2*(.251+u0)*pi*.107**2,'lower')

    a,c=.304,.453
    b=2*a-c
    area=4*a*a-2*b*b
    first=c*b*b+2*a*(c*c-b*b)-2*(c**3-b**3)/3
    assert .224+.31*.224+.081<c and .220+.185*.220+.074<c
    assert .113+.078<.247-.119*c
    det=1+.31*.185
    assert (.074+.185*.081)/det<.224 and (.081+.31*.074)/det<.220
    add(hypot(a,c-a,.247+.21*c),
        2*(.247*area-.119*first),pi*(.448*.081*.078+.440*.074*.070),
        overlap=4*.081*.074/det,gap=.226-.078-.070,overlap_type='exact')

    assert (.220/.340)**3+(.177/.302)**3<1.
    add(hypot(.340,.302+.035),
        2*pi*.340**2*.302*gamma(4/3)*gamma(5/3),
        2*(.047+.060+.049)*3*sqrt(3)*.110**2,
        overlap=pi*.110**2,gap=.128-.060-.049,overlap_type='lower')

    r,s=.367,.023
    r2=r*r+s*s/2
    r4=r**4+3*r*r*s*s+3*s**4/8
    rho=hypot(.170,.248)
    assert rho<r-s and .098+.052+.018<.241-.26*rho**2
    add(hypot(r+s,.241+.018),2*pi*(.241*r2-.13*r4),4*.116*.496*.104,
        overlap=4*.116**2,gap=2*(.098*15*(.112-.058)-.052),overlap_type='exact')
    return rows


if __name__=='__main__':
    rows=bounds()
    with (HERE/'bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
