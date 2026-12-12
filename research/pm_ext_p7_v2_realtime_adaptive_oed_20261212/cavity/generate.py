"""Offline synthetic instrument generation. Neither the controller nor the fitter imports this file."""
from common import *
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates
import gc, platform
FRAC=np.array([.033,.041,.052,.066,.078,.037,.044,.053,.064,.076])
def draw(idx,fi):
    rng=np.random.default_rng(712122800+idx)
    shape=np.array([1.12,1.,.9])
    n=1+int(idx>5)
    volume=FRAC[idx-1]*(np.array([.54,.46]) if n==2 else np.array([1.]))
    rotation=Rotation.random(n,rng=rng).as_matrix()
    radii=(volume*3/(4*np.pi*shape.prod()))[:,None]**(1/3)*shape
    level=rng.uniform([3.1,2.7][:n],[3.95,3.65][:n])
    half=(np.sum((rotation*radii[:,None,:])**2,axis=2))**.5
    weak=idx%2==0
    def proposals(j):
        p=rng.uniform(half[j]-.49,.49-half[j],size=(12000,3))
        return p[np.linalg.norm(p,axis=1)>=.16][:4096]
    points=proposals(0)
    assert len(points)==4096
    intensity=map_coordinates(fi.reshape(6,6,6),((points+.5)*6-.5).T,order=1,mode='nearest')
    quartile=np.quantile(intensity,.25)
    valid=np.where(intensity<=quartile)[0] if weak else np.arange(len(points))
    i=valid[0]
    centers=points[i:i+1].copy()
    if n==2:
        q=proposals(1)
        diff=q-centers
        d=np.linalg.norm(diff,axis=1)
        u=diff/d[:,None]
        gap=d-sum(np.linalg.norm((u@rot)*r,axis=1) for rot,r in zip(rotation,radii))
        use=np.flatnonzero(gap>=.08)[0]
        centers=np.vstack((centers,q[use]))
    return dict(idx=idx,weak=weak,level=level,radii=radii,rotation=rotation,centers=centers,
                gap=gap[use] if n==2 else 0.,volume=volume,local_empty_fi=intensity[i],q25=quartile,
                empty_fi_percentile=np.mean(intensity<=intensity[i]))
def raster(par,n,sub):
    g=center_grid(n*sub)
    x=np.zeros(g.shape[:-1])
    parts=[];cores=[];rho=[]
    for c,rot,rad,level in zip(par['centers'],par['rotation'],par['radii'],par['level']):
        t=np.linalg.norm(((g-c)@rot)/rad,axis=-1)
        fraction=(t<=1).reshape(n,sub,n,sub,n,sub).mean(axis=(1,3,5))
        parts.append(fraction)
        x+=(t<=1)*level
        rho.append(np.linalg.norm(((center_grid(n)-c)@rot)/rad,axis=-1))
        cores.append(rho[-1]<=.65)
    return dict(x=x.reshape(n,sub,n,sub,n,sub).mean(axis=(1,3,5)),fraction=np.array(parts),
                core=np.array(cores),rho=np.array(rho))
def generate(work):
    work.mkdir(parents=True,exist_ok=True)
    for name in ('public.npz','input_receipt.json','seal.json'):
        if (work/name).exists():raise RuntimeError(f'refusing overwrite of {name} in {work}')
    for name in ('vault','instrument'):
        (work/name).mkdir(exist_ok=True)
    t=perf_counter()
    pub=make_design(work)
    codes,held=pattern()
    assert np.unique(np.vstack((codes,held)),axis=0).shape==(N+8,8)
    private={};instruments={}
    for idx,name in enumerate(NAMES,start=1):
        par=draw(idx,pub['FI'].mean(0))
        q=raster(par,6,7)
        fine=raster(par,12,4)
        assert .03<=fine['fraction'].sum(0).mean()<=.08
        assert fine['core'].any(axis=(1,2,3)).all()
        private[name]=dict(**par,**q,**{'fine_'+k:a for k,a in fine.items()})
        rng=np.random.default_rng(712122900+idx)
        instruments[name]=dict(tol=rng.uniform(.995,1.005,size=(8,3,3)),
                               thermal_unit=wave_noise(rng,24,4))
        private[name].update(h1_noise=HOLDOUT_SIGMA*noise(rng,(2,4)),
                             h2_noise=HOLDOUT_SIGMA*wave_noise(rng,8,4))
    index=np.stack(np.broadcast_arrays(np.array([12,13])[:,None],ACTIVE4))
    gamma=loads(held,frequency=H2_FREQUENCY)
    geo=dict(h1_obs_indices=index,h2_active=ACTIVE4,h2_code=held,h2_gamma=gamma)
    audit={}
    for label,freq,extra in (('train',1.,False),('h1',1.,True),('h2',H2_FREQUENCY,False)):
        m=make_model('closed_modal',freq,fine=12,holdout=extra,geometry_config=CONFIG['geometry_config'])
        z0=m.forward(np.zeros(m.shape))[0]; s0=z_to_s(z0)[0]
        if label=='train':
            np.testing.assert_allclose(z0,pub['z_empty_coarse'],atol=1e-13,rtol=1e-13)
        else:geo['z_'+label+'_empty']=z0
        audit[label]=dict(setup_s=m.setup_seconds,items=[])
        for name,par in private.items():
            z=m.forward(par['fine_x'],audit=True)[0]
            a=m.last_audit.copy()
            assert max(a['relative_state_residual'],a['relative_reciprocity_error'])<1e-9
            s=z_to_s(z)[0]
            a.update(name=name,max_singular=float(np.linalg.norm(s,2)))
            assert a['max_singular']<=1+1e-11
            audit[label]['items'].append(a)
            par[label+'_Z']=z
            if label=='train':
                instruments[name]['S']=s
            else:
                f=(lambda S:S[tuple(index)]) if label=='h1' else (lambda S:load(S,ACTIVE4,gamma)[0])
                par[label+'_empty']=f(s0)
                par[label+'_clean']=f(s)
                par[label+'_raw']=f(s)+par[label+'_noise']
        del m
        gc.collect()
        progress('finished fine-grid '+label)
    write_npz(work/'prediction_geometry.npz',**geo)
    for name in NAMES:
        write_npz(work/'instrument'/(name+'.npz'),**instruments[name])
        write_npz(work/'vault'/(name+'.npz'),**private[name])
    audit.update(time=now(),elapsed_s=perf_counter()-t,geometry=CONFIG,python=sys.version,
                 platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
                 source={'freeze':hashfile(HERE/'FREEZE_ZH.md'),'generator':hashfile(Path(__file__)),
                         'common':hashfile(HERE/'common.py')},
                 files={str(p.relative_to(work)):hashfile(p) for p in sorted(work.rglob('*.npz'))})
    write_json(work/'input_receipt.json',audit)
    progress(f'closed synthetic input complete in {perf_counter()-t:.2f} s')
if __name__=='__main__':generate(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
