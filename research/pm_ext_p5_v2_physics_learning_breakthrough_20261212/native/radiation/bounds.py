"""Rational certificate for the ideal 24^3 five-frequency discretization.

Standard library only. No fixture is constructed, no material is read, and no
field equation is solved. Each published decimal bound is rounded outwards.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path
import argparse, csv, json

HERE=Path(__file__).resolve().parent
P0=Q("3.14159265358979")
P1=Q("3.14159265358980")
T=Q(".502")
H=Q(5,96)
U=Q("5.5")
PORTS=18
FREQ=tuple(map(Q,("2.4","3","3.6","4.2","4.6")))


def atan_bounds(n):
    # Alternating arctan(1/n) series, last signs minus and plus.
    m=14
    low=sum(Q((-1)**j,(2*j+1)*n**(2*j+1)) for j in range(m))
    return low, low+Q(1,(2*m+1)*n**(2*m+1))


def decimal(x,upper=False,places=14):
    n=x*10**places
    y=-((-n.numerator)//n.denominator) if upper else n.numerator//n.denominator
    digits=str(abs(y)).rjust(places+1,"0")
    return ("-" if y<0 else "")+digits[:-places]+"."+digits[-places:]


def hi(x):return decimal(x,upper=True)


def lo(x):return decimal(x,upper=False)


def duffy(m):
    # 24 integral u^(2+2m)(1-u)(1-uv)(1-uw)(1+v²+w²)^m over the unit cube.
    total=Q(0)
    for i in range(m+1):
        for j in range(m+1-i):
            for a,b,c in product((0,1),repeat=3):
                coeff=24*comb(m,i)*comb(m-i,j)*(-1)**(a+b+c)
                total+=Q(coeff,(3+2*m+a+b+c)*(1+2*i+b)*(1+2*j+c))
    return total


def common():
    a,b=atan_bounds(5)
    c,d=atan_bounds(239)
    assert P0<16*a-4*d<16*b-4*c<P1
    assert 2*P1*FREQ[-1]/3<Q("9.64") and 2*P1*FREQ[-1]*H/3<T
    assert Q(".79433")**10>Q(".1")
    assert [duffy(m) for m in range(3)]==[1,Q(1,2),Q(11,30)]
    # Integral of [(1-P5)/(1-x)]² on [-1,1].
    poly=[Q(v,8) for v in (8,-7,-7,63,63)]
    integral=sum(s*t*Q(2,i+j+1) for i,s in enumerate(poly) for j,t in enumerate(poly)
                 if (i+j)%2==0)
    assert integral==30
    def numerator(z):return 2*z**4+2*z**2+6
    assert numerator(2*T)<Q("3.2")**2 and numerator(T)<Q("2.6")**2
    assert Q("1.42")**2>2 and Q("2.45")**2>6 and Q("1.74")**2>3
    assert Q(".41")**2>Q(1,6)
    near1=26*Q("3.2")*(2*integral+1)/(4*P0)
    near2=98*Q("2.6")/(4*P0)
    far=Q(0)
    for m in range(3,24):
        r=m-Q(".41")
        far+=(24*m*m+2)*(Q("1.42")*T*T/r+Q("1.42")*T/r**2+Q("2.45")/r**3)/(4*P0)
    diagonal=Q("1.74")*(Q(1,3)+2*T*T/P0)
    assert near1+near2+far+diagonal<663
    assert Q(".887")**2<1-Q(".46")**2
    gap=Q("1.1")*Q(".887")*(1-(2*P1/9)**2/2)-Q(".625")
    d=Q(".11")
    assert gap>d
    MB2=(Q(5,4)**3*PORTS)*numerator(Q("9.64")*d)/(4*P0*d**3)**2
    assert MB2<1200**2
    return dict(n=24,side="5/4",voxel_width="5/96",xmax="11/2",number_of_ports=PORTS,
                pi_lo=lo(P0),pi_hi=hi(P1),kh_hi=hi(T),duffy_moments=["1","1/2","11/30"],
                p5_polynomial_integral="30",near_shell_1_hi=hi(near1),near_shell_2_hi=hi(near2),
                far_shells_hi=hi(far),self_frobenius_hi=hi(diagonal),
                sum_block_majorants_hi=hi(near1+near2+far+diagonal),G_norm_hi=663,
                distance_main_lo=lo(gap),distance_probes_lo="0.335",scaled_B_frobenius_hi=1200,
                I_minus_Gamma_Sbb_singular_lo="0.20567")


def certificate(f):
    # For R=k³/(6π)=4π² f³/81 use the same π throughout.
    t=2*P1*f*H/3
    radiation=4*P1**2*f**3/81
    gamma=Q(".72")/(4*P0**2*f**3/81)
    eta=Q(".06")/f
    beta=eta/(U*(1+eta**2))
    near=t**4/360
    self_term=11*t**4/3600
    error=H**3*radiation*(124*near+self_term)
    margin=beta-error
    port_excess=t**4/(432*(1-t*t/12))
    series=Q(".72")*PORTS*port_excess
    r=Q(".13")-series
    # Also allow independent once-only binary32 coefficient casts. The input
    # x remains real-valued; there is no per-call material quantizer here.
    u=Q(1,2**24)
    g32=663*u+Q(1,2**100)
    b32=1200*u+Q(1,2**100)
    a32=margin-g32
    r32=r-gamma*(2*b32)**2/(4*a32)
    assert margin>Q(".0022234") and r>Q(".128057")
    assert a32>Q(".002183") and r32>Q(".128057")
    assert beta>error and series<Q(".001943")
    assert margin/(margin+663)>Q(".00000335")
    return dict(f_GHz=str(f.numerator//f.denominator)+"."+str((10*f.numerator//f.denominator)%10),
           kh_hi=hi(t),eta_lo=lo(eta),R_hi=hi(radiation),coupling_hi=hi(gamma),
           beta_lo=lo(beta),near_weight_difference_hi=hi(near),self_weight_difference_hi=hi(self_term),
           negative_part_G_hi=hi(error),field_margin_lo=lo(margin),
           field_singular_lo=lo(margin/(margin+663)),port_factor_excess_hi=hi(port_excess),
           series_resistance_needed_hi=hi(series),hermitian_Z_lo=lo(r),
           contrast_sufficient_limit_lo=lo(eta/((1+eta*eta)*error)),
           G_cast_error_hi=hi(g32),scaled_B_cast_error_per_side_hi=hi(b32),
           cast_field_margin_lo=lo(a32),cast_hermitian_Z_lo=lo(r32))


def run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    fixed=common()
    rows=[certificate(f) for f in FREQ]
    with (folder/"certificate.csv").open("w",newline="") as f:
        c=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
    (folder/"constants.json").write_text(json.dumps(fixed,indent=2)+"\n")
    print("Five rational enclosures. Last frequency",rows[-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    run(parser.parse_args().out)
