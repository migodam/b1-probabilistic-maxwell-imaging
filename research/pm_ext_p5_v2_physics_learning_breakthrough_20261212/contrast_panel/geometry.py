"""Six original composite geometries for sealed acquisition only. No historic targets."""
import numpy as np
from scipy.spatial.transform import Rotation


def values(i,uvw,phi,low,mid,wall,peak):
    u,v,w=uvw.T
    partition=w<.063*np.sin(8.3*u+phi)+.14*v
    host=np.where(partition,mid if i<3 else low,wall if i<3 else mid)
    host+=.14*np.sin(8*v+phi)*np.cos(12*u-4*w)
    air=np.zeros(len(u),dtype=bool)
    core=np.zeros_like(air)
    filling=np.zeros(len(u))
    if i==0:
        q=v-.066*(u/.32)**2
        r=w-.030*np.sin(6*u+phi)
        planes=np.full(len(u),-np.inf)
        for j in range(5):
            angle=2*np.pi*j/5+phi
            planes=np.maximum(planes,q*np.cos(angle)+r*np.sin(angle))
        inside=(np.abs(u)<.32)&(planes<.287*(1-.10*(u/.32)**2))
        air=(u/.214)**6+((q-.018)/.175)**2+((r+.009)/.155)**2<1.
    elif i==1:
        th=np.arctan2(v,u)
        p=np.hypot(u,v)-.285-.014*np.sin(3*th+phi)
        q=w-.028*np.sin(2*th-phi)
        inside=(p/.173)**2+(q/.196)**2<1.
        air=((p-.012)/.090)**2+((q+.010)/.105)**2<1.
    elif i==2:
        th=3.6*w+phi
        p=u*np.cos(th)+v*np.sin(th)
        q=-u*np.sin(th)+v*np.cos(th)
        t=(p/.400)**2+(q/.350)**2
        inside=(t<1.)&(w>-(.276-.040*q/.350)*(1-.16*t))&(w<(.302+.062*p/.400)*(1-.15*t))
        air=((np.abs((p+.036)/.251)**3+((q-.015)/.170)**2<1.)&
             (w>-.129+.018*p/.400)&(w<.117-.035*q/.350+.012*np.sin(10*p+phi)))
    elif i==3:
        p=u-.069*np.sin(6.5*w+phi)
        q=v+.20*u
        inside=(p/.383)**2+(q/.326)**2+(w/.320)**2+.20*np.abs(p*q)/(.383*.326)<1.
        for lower,upper,pc,qc,d,e,level in [(-.188,-.066,.052,-.026,.151,.114,peak-.23),
                                           (-.066,.074,.036,.019,.195,.153,peak),
                                           (.074,.187,.082,-.041,.113,.129,peak-.11)]:
            part=(w>=lower)&(w<upper)&(((p-pc)/d)**2+((q-qc)/e)**2<1.)
            assert not np.any(part&core)
            core|=part
            filling[part]=level
    elif i==4:
        th=3.*w+phi
        p=u*np.cos(th)+v*np.sin(th)
        q=-u*np.sin(th)+v*np.cos(th)
        psi=np.arctan2(v,u)
        inside=(np.abs(w)<.335)&(np.hypot(u,v)<(.319+.037*np.cos(3*psi+phi))*(1-.16*(w/.335)**2))
        for j in (-1,1):
            t=np.abs(p-.015*j)/.165
            part=((t<1.)&(np.abs(q-j*(.080+.020*np.sin(13*p+phi)))<.052*(1-.50*t*t))&
                  (np.abs(w-.013*j)<.207*(1-.20*t*t)))
            assert not np.any(part&core)
            core|=part
            filling[part]=peak if j==1 else peak-.18
    elif i==5:
        p=u+.23*v
        q=v
        r=w-.025*np.cos(11*v+phi)
        inside=((np.abs(p)+.080)**2+q*q+(r/.90)**2)<.419**2
        t=r-.25*q+.20*p
        h=np.where(q>=.015,.11,.064)
        ellipse=((p-.042)/.197)**2+((q+.032)/.164)**2<1.
        core=ellipse&(p+.28*q<.176)&(t>-.102)&(t<h)
        filling=np.where(t>=0,peak,peak-.16)
    else:
        raise KeyError(i)
    assert not np.any((core|air)&~inside)
    x=np.where(core,filling,np.where(inside&~air,host,0.))
    assert np.array_equal(core,x>=3.90)
    assert np.array_equal(inside&~air,x>0)
    return x,x>0,air,core


def volume(name,seed,side):
    i=int(name[-2:])
    assert name==f'strong{i:02d}' and seed==261213761+i and side==1.25
    rng=np.random.default_rng([seed,9136])
    Q=Rotation.random(random_state=rng).as_matrix()
    center=rng.uniform(-.037,.037,size=3)
    scale=rng.uniform(.975,1.015)
    phi=rng.uniform(0.,2*np.pi)
    low,mid,wall,peak=(rng.uniform(1.18,1.68),rng.uniform(2.24,2.75),
                       rng.uniform(3.09,3.44),rng.uniform(4.78,5.35))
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
    assert np.all(x[void==1.]==0.) and np.all(x[core==1.]>=4.55-1.e-12)
    assert np.any(void==1.)==(i<3) and np.any(core==1.)==(i>=3)
    assert np.any(void>0)==(i<3) and np.any(core>0)==(i>=3)
    assert np.array_equal(x>0,material>0)
    return dict(x_fine=x,x24=x,material_fraction=material,void_fraction=void,
                core_fraction=core,roi_fraction=roi,void_mask=void>=.50,air_mask=void==1.,
                core_mask=core>=.50,roi_mask=roi>0,feature_mask=roi>0)
