"""Analytic enclosure and volume bounds from the acquisition contract. No arrays."""
from pathlib import Path
from math import sqrt, pi, gamma, hypot, asin
import csv, json

HERE=Path(__file__).resolve().parent

def bounds():
    rows=[]
    cfg=json.loads((HERE/'freeze.json').read_text())
    def add(radius,host,phase,bound='exact',thickness=None):
        n=len(rows)
        item=cfg['items'][n]
        coordinate=1.018*radius+.038
        assert coordinate<.625 and 0<phase<host
        out=dict(material=item['name'],short_zh=item['short_zh'],r_outer_max=radius,
                 extent_max=coordinate,outer_volume_upper=host,phase_volume_lower=phase,
                 volume_fraction_lower=phase/host,volume_fraction_type=bound)
        out.update(core_w_thickness=thickness,coarse_grid_spacing=1.25/12,
                   min_core_thickness_cells=.976*thickness*12/1.25 if thickness else None,
                   max_core_thickness_cells=1.018*thickness*12/1.25 if thickness else None)
        rows.append(out)

    r=.423
    h=r-.610/sqrt(3)
    assert .610/sqrt(2)>r
    assert .162+.128<min(r,.610/sqrt(3)) and sqrt(3)*.162>2*.128
    add(r,4*pi*r**3/3-8*pi*h**2*(r-h/3),4*pi*.110*.123*.128)

    assert ((.091+.144)/.307)**4+((.039+.017+.099)/.284)**4<1.
    add((.374**4+.307**4+.284**4)**.25,
        8*.374*.307*.284*gamma(1.25)**3/gamma(1.75),
        (pi*.144**2+4*.091*.144)*.198)

    a,b=.181,.025
    avg2=a*a+b*b/2
    avg4=a**4+3*a*a*b*b+3*b**4/8
    assert hypot(.206,.147/.88)<.396
    add(.396+.081,4*pi*.396**3*.88/3,.254*pi*(avg2-.31*avg4/(2*.206**2)))

    r,c,l=.186,.024,1.22
    z=(sqrt((1+l*l)*r*r-c*c)-c*l)/(1+l*l)
    assert hypot(r+hypot(.038,.021),.144+r*hypot(.34,.13))<.348
    add(sqrt(1.5)*.348,8*(2-sqrt(2))*.348**3,
        (pi*r*r-r*r*asin(z/r)+c*z)*.288,thickness=.288)

    rho=(.337+.03*.278)/(1-.03*.21)
    assert .242<.337-.13*.133 and .133+.21*.242<.278
    add(hypot(rho,.278+.21*rho),pi*rho*rho*.556,
        pi*(.222*.188-.151*.123)*.162,'lower',.162)

    assert (.203**2+.098**2)/.302**2+(.073/.248)**2<1.
    assert .54*(.203-.116)+.056<.104
    add(max(.391+.073,.392+.068),
        4*pi*(.324*.391*.266+.392*.302*.248)/3,
        (.406**2-2*(.406-.301)**2)*.112,'lower',.112)
    return rows


if __name__=='__main__':
    data=bounds()
    with (HERE/'bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
