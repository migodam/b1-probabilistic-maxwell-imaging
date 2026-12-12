"""Original independent 3-D interface panel. Geometry is offline-only."""
import numpy as np
from scipy.spatial.transform import Rotation


def values(i,uvw,phi,low,mid,wall,peak):
    u,v,w=uvw.T
    below=v+.21*u-.13*w<.047*np.cos(15*w+phi)
    host=np.where(below,mid if i<3 else low,wall if i<3 else mid)
    host+=.11*np.cos(11*v-6*w)*np.sin(13*u+phi)
    air=np.zeros(len(u),dtype=bool)
    core=np.zeros_like(air)
    if i==0:
        inside=(u*u+v*v+w*w<.423**2)&(abs(u)+abs(v)+abs(w)<.610)
        for j in range(3):
            t=phi+2*np.pi*j/3
            p=u*np.cos(t)+v*np.sin(t)-.162
            q=-u*np.sin(t)+v*np.cos(t)
            chamber=(p/.110)**2+(q/.123)**2+(w/.128)**2<1.
            assert not np.any(chamber&air)
            air|=chamber
    elif i==1:
        inside=(u/.374)**4+(v/.307)**4+(w/.284)**4<1.
        p=(u+2*v)/np.sqrt(5.)
        q=(-2*u+v)/np.sqrt(5.)
        tri=2*np.arcsin(np.sin(27*p+phi))/np.pi
        disk=np.maximum(abs(p)-.091,0.)**2+q*q<.144**2
        air=disk&(abs(w-.039*tri-.017*abs(q)/.144)<.099)
    elif i==2:
        rho=np.hypot(u,v)
        r=w-.081*(u*u-v*v)/.396**2
        angle=np.arctan2(v,u)
        inside=rho*rho+(r/.88)**2<.396**2
        lobes=rho<.181+.025*np.cos(7*angle+phi)
        air=lobes&(abs(r-.020*np.sin(18*u+phi))<.127*(1-.31*(rho/.206)**2))
    elif i==3:
        inside=np.maximum(np.maximum(u*u+v*v,v*v+w*w),w*w+u*u)<.348**2
        p=u-.038
        q=v+.021
        core=(p*p+q*q<.186**2)&(p<.024+1.22*abs(q))&(abs(w-.34*p+.13*q)<.144)
    elif i==4:
        inside=(np.hypot(u,v)<.337+.08*w-.05*abs(w))&(abs(w+.21*u)<.278)
        outer=((u+.020)/.222)**2+(v/.188)**2<1.
        cut=((u-.074)/.151)**2+(v/.123)**2>1.
        core=outer&cut&(abs(w-.052*np.sin(14*v+phi))<.081)
    elif i==5:
        top=(u/.324)**2+(v/.391)**2+((w-.073)/.266)**2<1.
        bottom=(u/.392)**2+(v/.302)**2+((w+.068)/.248)**2<1.
        inside=top|bottom
        h=.48*np.maximum(abs(u)-.116,0.)-.54*np.maximum(abs(v)-.116,0.)
        core=(np.maximum(abs(u),abs(v))<.203)&(abs(u)+abs(v)<.301)&(abs(w-h)<.056)
    else:
        raise KeyError(i)
    assert not np.any((core|air)&~inside)
    x=np.where(core,peak,np.where(inside&~air,host,0.))
    assert np.array_equal(core,x>=3.90)
    assert np.array_equal(inside&~air,x>0)
    return x,x>0,air,core


def volume(name,seed,side):
    i=int(name[-2:])
    assert name==f'moment{i:02d}' and seed==261213961+i and side==1.25
    rng=np.random.default_rng([seed,9177])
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
    assert np.all(x[void==1.]==0.) and np.all(x[core==1.]>=4.81-1.e-12)
    assert np.any(void==1.)==(i<3) and np.any(core==1.)==(i>=3)
    assert np.any(void>0)==(i<3) and np.any(core>0)==(i>=3)
    assert np.array_equal(x>0,material>0)
    return dict(x_fine=x,x24=x,material_fraction=material,void_fraction=void,
                core_fraction=core,roi_fraction=roi,void_mask=void>=.50,air_mask=void==1.,
                core_mask=core>=.50,roi_mask=roi>0,feature_mask=roi>0)
