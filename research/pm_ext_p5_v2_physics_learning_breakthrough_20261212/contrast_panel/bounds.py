"""Geometry-only inclusion and volume bounds. Uses no arrays, seeds, or measurements."""
from math import pi,cos,tan,hypot,sqrt,acos
from pathlib import Path
import csv


def derive():
    volume=[]
    def add(i,radius,out,inner,kind,check):
        edge=.037+1.015*radius
        assert edge<.625 and 0<inner<out and check<1.
        volume.append(dict(name=f'strong{i:02d}',local_outer_radius_bound=radius,
                           global_axis_bound=edge,interior_test_upper=check,
                           envelope_volume_upper_unscaled=out,interior_volume_lower_unscaled=inner,
                           volume_fraction_lower=inner/out,bound_type=kind))
    a=.287
    add(0,hypot(.32,a/cos(pi/5)+hypot(.066,.030)),
        5*tan(pi/5)*a*a*.64*(1-.20/3+.01/5),
        pi*.175*.155*.428*(1-1/7),'exact',
        max(.214/.32,(.175+hypot(.018,.009))/(a*.90)))
    add(1,hypot(.285+.014+.173,.196+.028),
        2*pi*pi*.285*.173*.196,2*pi*pi*(.285+.012)*.090*.105,'exact',
        max(.090/.173,.105/.196)+hypot(.012/.173,.010/.196))
    test02=max((.287/.400)**2+(.185/.350)**2,
               (.129+.018*.287/.400)/((.276-.04)*.84),
               (.117+.035*.185/.350+.012)/((.302-.062)*.85))
    add(2,hypot(.400,.364),
        pi*.400*.350*(.276*(1-.16/2)+.302*(1-.15/2)),
        pi*.251*.170*(.246-.035*.185/.350-.012-.018*.287/.400),
        'lower',test02)
    test03=max((p/.383)**2+(q/.326)**2+(w/.320)**2+.2*p*q/(.383*.326)
               for p,q,w in [(.203,.140,.188),(.231,.172,.074),(.195,.170,.187)])
    add(3,.383+.069+.20*(.383+.069),
        4*pi*.383*.326*.320/3,
        pi*(.122*.151*.114+.140*.195*.153+.113*.113*.129),
        'lower',test03)
    assert .080-.020>.052  # opposite vanes are disjoint
    add(4,hypot(.335,.356),
        pi*(.319**2+.037**2/2)*.670*(1-.32/3+.16**2/5),
        4*.165*.104*.414*(1-.70/3+.10/5),'exact',
        max(.220/.335,hypot(.180,.152)/((.319-.037)*.84)))
    t=.197+hypot(.042,.032)
    z=(.176-.042+.28*.032)/hypot(.197,.28*.164)
    h=.419-.080
    add(5,.419+.23*.419+.025,
        2*.90*pi*h*h*(.419-h/3),
        .166*.197*.164*(pi-acos(z)+z*sqrt(1-z*z)),
        'lower',hypot(t+.080,(.11+hypot(.25,.20)*t)/.90)/.419)
    return volume


if __name__=='__main__':
    rows=derive()
    with Path(__file__).with_name('bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
