"""New interface panel, synthetic data generation only. No observed arrays or templates."""
import numpy as np
from scipy.spatial.transform import Rotation


def values(i,uvw,phi,low,mid,wall,peak):
    u,v,w=uvw.T
    below=u-.16*v+.28*w<.061*np.sin(14*v+3*w+phi)
    host=np.where(below,mid if i<3 else low,wall if i<3 else mid)
    host+=.10*np.sin(9*u+7*v+phi)*np.cos(17*w)
    air=np.zeros(len(u),dtype=bool)
    core=np.zeros_like(air)
    filling=np.zeros(len(u))
    def add(mask,level):
        assert not np.any(mask&core)
        core[mask]=True
        filling[mask]=level
    if i==0:
        origin=np.array([-.028,-.024,-.021])
        points=uvw-origin
        d2=np.full(len(u),np.inf)
        for end in [(-.290,-.115,.095),(.206,-.202,-.127),(.087,.291,.180)]:
            direction=np.asarray(end)-origin
            alpha=np.clip(points@direction/(direction@direction),0.,1.)
            gap=points-alpha[:,None]*direction
            d2=np.minimum(d2,np.einsum('ij,ij->i',gap,gap))
        inside=d2<.157**2
        air=d2<.104**2
    elif i==1:
        grid=[-.302,-.137,.018,.157,.302]
        q=v-np.interp(u,grid,[-.090,.080,.010,-.096,.071])
        r=w-np.interp(u,grid,[.050,.073,-.088,.013,.076])
        inside=(abs(u)<.296)&(abs(q)/.218+abs(r)/.202<1.)
        air=(abs(u)<.245)&(abs(q)/.157+abs(r)/.141<1.)
    elif i==2:
        t=u/.302
        d=.151*(1-t*t)**2
        angle=2.18*t+phi
        y=d*np.cos(angle)
        z=d*np.sin(angle)
        d2=np.minimum((v-y)**2+(w-z)**2,(v+y)**2+(w+z)**2)
        inside=(abs(u)<.302)&(d2<.161**2)
        air=(abs(u)<.251)&(d2<.107**2)
    elif i==3:
        r=w-.21*u+.17*v
        inside=(np.maximum(abs(u),abs(v))<.304)&(abs(u)+abs(v)<.453)&(abs(r)<.247-.119*abs(u-v))
        a=(abs(u)<.224)&(((v-.31*u)/.081)**2+((r-.113)/.078)**2<1.)
        b=(abs(v)<.220)&(((u+.185*v)/.074)**2+((r+.113)/.070)**2<1.)
        add(a,peak)
        add(b,peak-.14)
    elif i==4:
        r=w-.035*np.sin(15*u+phi)*np.cos(9*v)
        inside=(np.hypot(u,v)/.340)**3+(abs(r)/.302)**3<1.
        for j,e,drop in [(-1,.047,.18),(0,.060,0.),(1,.049,.09)]:
            part=abs(r-.128*j)<e
            for m in range(3):
                angle=phi+.62*j+2*np.pi*m/3
                part&=(u*np.cos(angle)+v*np.sin(angle)<.110)
            add(part,peak-drop)
    elif i==5:
        rho=np.hypot(u,v)
        inside=(rho<.367+.023*np.sin(5*np.arctan2(v,u)+phi))&(
            abs(w-.018*np.sin(16*u)*np.cos(7*v))<.241-.26*rho**2)
        for j in (-1,1):
            a=(abs(u-.112*j)<.058)&(abs(v)<.248)&(abs(w-.098*j*np.clip(15*v,-1,1))<.052)
            b=(abs(v-.112*j)<.058)&(abs(u)<.248)&(abs(w+.098*j*np.clip(15*u,-1,1))<.052)
            add(a,peak)
            add(b,peak-.12)
    else:
        raise KeyError(i)
    assert not np.any((core|air)&~inside)
    x=np.where(core,filling,np.where(inside&~air,host,0.))
    assert np.array_equal(core,x>=3.90)
    assert np.array_equal(inside&~air,x>0)
    return x,x>0,air,core


def volume(name,seed,side):
    i=int(name[-2:])
    assert name==f'trans{i:02d}' and seed==261214381+i and side==1.25
    rng=np.random.default_rng([seed,9288])
    Q=Rotation.random(random_state=rng).as_matrix()
    center=rng.uniform(-.038,.038,size=3)
    scale=rng.uniform(.976,1.018)
    phi=rng.uniform(0.,2*np.pi)
    low,mid,wall,peak=(rng.uniform(1.20,1.66),rng.uniform(2.16,2.77),
                       rng.uniform(3.04,3.47),rng.uniform(4.81,5.43))
    samples=(np.arange(96)+.5-48)*(side/96)
    averages=np.zeros((4,24,24,24),np.float64)
    for start in range(0,96,8):
        P=np.stack(np.meshgrid(samples[start:start+8],samples,samples,indexing='ij'),axis=-1).reshape(-1,3)
        uvw=((P-center)@Q)/scale
        for j,arr in enumerate(values(i,uvw,phi,low,mid,wall,peak)):
            averages[j,start//4:start//4+2]=arr.reshape(2,4,24,4,24,4).mean(axis=(1,3,5))
    x,material,void,core=averages
    roi=core+void
    assert np.isfinite(averages).all() and x.min()>=0 and x.max()<=5.5
    for fraction in (material,void,core,roi):
        assert fraction.min()>=0 and fraction.max()<=1
        assert np.array_equal(fraction*64,np.rint(fraction*64))
    assert np.all(core<=material) and np.all(void+material<=1.)
    assert np.all(x[void==1.]==0.) and np.all(x[core==1.]>=4.63-1.e-12)
    assert np.any(void==1.)==(i<3) and np.any(core==1.)==(i>=3)
    assert np.any(void>0)==(i<3) and np.any(core>0)==(i>=3)
    assert np.array_equal(x>0,material>0)
    return dict(x_fine=x,x24=x,material_fraction=material,void_fraction=void,
                core_fraction=core,roi_fraction=roi,void_mask=void>=.50,air_mask=void==1.,
                core_mask=core>=.50,roi_mask=roi>0,feature_mask=roi>0)
