"""Fixed piecewise-constant refinement and a sharp 12-cubed independent reference."""
from boundary import *
from score import one_group
from aggregate import ARMS
def field_cubes(box,n):
    # Exactly the same cube for n a multiple of three.
    p,h=grid(n)
    keep=np.flatnonzero(np.max(abs(p),axis=1)<.04)
    assert len(keep)==(n//3)**3
    m=restrict(box,n,keep)
    return sample(m,np.full((1,len(keep)),1.5))
def effect(c,f,z,d):
    return measure(z+d,loads(c,f))-measure(z,loads(c,f)), unobs(matched(z+d,f)[0]-matched(z,f)[0])
def fixed():
    c=read('E')['mobile'];rows=[];cost=[];zz={}
    for f in [3.,2.7,3.5]:
        v=view(c,f)
        t=clock()
        box=Box(designs()[v],f)
        z,d=take(v,f,'main',6)
        assert rel(box.zp,z)<1e-10
        x=inputs(6)
        for axis in [1,2,3]:x=np.repeat(x,2,axis=axis)
        selected=np.flatnonzero(x.sum(0))
        m=restrict(box,12,selected)
        dz=sample(m,x.reshape(6,-1)[:,selected])
        del m
        zz[f'fixed6_{f}']=dz
        for j,dd in enumerate(dz):
            a,h=effect(c,f,z,d[j]);b,k=effect(c,f,z,dd)
            rows.append(dict(f=f,material=j+1,src=6,ref=12,A=rel(a,b),H=rel(h,k),Z=rel(d[j],dd)))
        mesh=[3,6,12,18,24]
        cube={n:field_cubes(box,n)[0] for n in mesh}
        for n,dd in cube.items():
            zz[f'cube{n}_{f}']=dd
            for n2 in mesh:
                if n2<=n:continue
                a,h=effect(c,f,z,dd);b,k=effect(c,f,z,cube[n2])
                rows.append(dict(f=f,material=0,src=n,ref=n2,A=rel(a,b),H=rel(h,k),Z=rel(dd,cube[n2])))
        cost.append(dict(f=f,**runtime(t)))
        print('fixed',cost[-1],flush=True)
        del box
    table(DATA/'fixed_volume.csv',rows);table(DATA/'fixed_cost.csv',cost)
    np.savez_compressed(DATA/'fixed_Z.npz',**zz)
def sharp(c,arm):
    t=clock();out=ident('E',arm,12);out.mkdir(parents=True,exist_ok=True)
    seed=6121206;noise=seed_noise(seed);yy=[];hh=[];s0=[];h0=[];peak=[];state={}
    for f in [*c['fs'],oob]:
        name=view(c,f);z,d=take(name,f,'main',12)
        if orientation(c,f):
            X=inputs(12).reshape(6,-1)[:,turn(12,orientation(c,f))]
            keep=np.flatnonzero(X.sum(0))
            model=restrict(Box(designs()[name],f),12,keep)
            d=sample(model,X[:,keep])
            del model
        state[str(f)]=d
        hs=np.array([matched(z+di,f)[0] for di in d])
        ref=matched(z,f)[0]
        if f!=oob:
            ss=np.array([drive(z+di,loads(c,f))[0] for di in d])
            yy.append(np.stack([upper(s) for s in ss]))
            hh.append(np.array([unobs(h) for h in hs]))
            s0.append(measure(z,loads(c,f)));h0.append(unobs(ref))
            peak.append(np.linalg.svd(ss,compute_uv=False)[:,:,0].max(1))
        else:
            np.savez_compressed(out/'oob.npz',s=hs[:,W[0],W[1]],s0=ref[W],h=np.stack([unobs(h) for h in hs]),h0=unobs(ref))
    full=np.stack(yy,axis=1)
    np.savez_compressed(out/'ports.npz',**state)
    np.savez_compressed(out/'legal.npz',y=full+2*np.stack([noise[f] for f in c['fs']],axis=1),blank=s0)
    np.savez_compressed(out/'offline.npz',target=full,h=np.stack(hh,axis=1),h0=h0,peak=np.stack(peak,axis=1))
    dump(out/'acquire.json',dict(cfg=c,n=12,noise=seed,smax=np.max(peak),**runtime(t)))
    print(arm,runtime(t),flush=True)
def main():
    cases=read('E')
    for arm in ARMS:sharp(cases[arm],arm)
    run('E',ARMS,12,6,[1.],150)
    table(DATA/'summary_E_12_n6_r1_l150_main.csv',one_group('E',ARMS,12,'n6_r1_l150_main'))
if __name__=='__main__':
    if '--cube' in sys.argv:fixed()
    else:main()
