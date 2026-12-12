"""Post-seal attribution, with no additional fitting. Finite differences between saved states only."""
from grade import verify,Z
from solver import *
import argparse
def inner(a,b):
    return float(np.vdot(a.ravel(),b.ravel()).real)
def norm2(a):
    return inner(a,a)
def tile(x):
    return np.kron(x,np.ones((2,2,2)))
def correction(estimate,baseline,observation,sigma,which):
    if which=='h2':estimate,baseline,observation=map(take_upper,[estimate,baseline,observation])
    old=baseline-observation;change=baseline-estimate
    scale=2.*sigma**2*old.size
    l,d=norm2(old),norm2(change);ip=inner(old,change)
    motion=np.sqrt(d/l)
    align=ip/np.sqrt(l*d) if d>0 else 0.
    gain=(l-norm2(estimate-observation))/scale
    assert abs(gain-(2*ip-d)/scale)<1e-8*max(1.,l/scale)
    return dict(which=which,baseline_sigma=np.sqrt(l/scale),new_sigma=np.sqrt(norm2(old-change)/scale),
         motion=motion,alignment=align,required=.5*motion,headroom=align-.5*motion,
         directional=2*ip/scale,magnitude=d/scale,gain=gain,win=int(gain>0))
def material(estimate,truth):
    e=estimate-truth
    a=tile(mean12(e))
    b=e-a
    unit=norm2(truth)
    assert abs(inner(a,b))<1e-11*unit and abs(norm2(a)+norm2(b)-norm2(e))<1e-11*unit
    return dict(M=norm2(a)/unit,D=norm2(b)/unit,T=norm2(e)/unit)
def attribute(fraction=.30):
    batch,plan=verify()
    tag=plan['primary']
    m=[];w=[];h=[]
    ops=dict(A=create_op(1),L=create_op(1,linear=True),P=create_op(0))
    tick,cc=clock(),cpu()
    for ids,path in batch:
        if ids['arm']!='A' or ids['group']=='stress':continue
        paced(tick,cc,fraction)
        g=ids['group'];name=ids['target'];s=ids['snr']
        vals={}
        for arm in ('A','L','P','C'):
            with np.load(path.parent/f'{name}_{s}_{arm}.npz') as z:
                vals[arm]={k:z[tag+'_'+k] for k in ('x','material','h1','h2')}
        with np.load((SRC if g=='old' else J/'confirmation')/'vault'/f'{name}.npz') as t:
            y=t['x_fine']
            for arm,rec in vals.items():
                v=material(rec['material'],y)
                m.append(dict(group=g,target=name,snr=s,arm=arm,**v))
            for arm in ('L','P','C'):
                pair=dict(group=g,target=name,snr=s,base=arm)
                for which in ('h1','h2'):
                    r=correction(vals['A'][which],vals[arm][which],t[f'{which}_{s}'],float(t[f'{which}_sigma_{s}']),which)
                    w.append(dict(**pair,**r))
                if arm=='C':continue
                cube={}
                for ix,a in enumerate([arm,'A']):
                    for il,b in enumerate([arm,'A']):
                        x=vals[a]['x']
                        f=vals[a]['material'] if a==b else ops[b](x.ravel()).material
                        assert np.max(np.abs(mean12(f)-x))<1e-11
                        cube[ix,il]=material(f,y)
                for k in ('T','D','M'):
                    v00,v01,v10,v11=(cube[tok][k] for tok in ((0,0),(0,1),(1,0),(1,1)))
                    dL=.5*(v00-v01+v10-v11)
                    dx=.5*(v00-v10+v01-v11)
                    assert abs(dL+dx-(v00-v11))<1.e-12
                    if k=='M':assert abs(dL)<1e-12
                    h.append(dict(**pair,part=k,base_base=v00,base_network=v01,new_base=v10,new_network=v11,
                                  mapping_gain=dL,iterate_gain=dx,gain=v00-v11,interaction=v00+v11-v01-v10))
    assert (len(m),len(w),len(h))==(96,144,144)
    for fn,data in [('energy',m),('direction',w),('swap',h)]:write_csv(Z/(fn+'.csv'),data)
    print('paired material and complex-wave attribution',len(m),len(w),len(h))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fraction',type=float,default=.30)
    a=p.parse_args()
    attribute(a.fraction)
