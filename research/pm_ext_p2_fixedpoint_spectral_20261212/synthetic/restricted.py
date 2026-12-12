"""Can a port feedback update change DPCS-tangent propagation?"""
from invert import *
from cie3d import _Frequency, _Fourier, _material_least_squares
from dataclasses import replace

def rel(a,b):
    return norm(a-b)/norm(b)

def run(root):
    beg,t0 = clock(),cpu()
    rng = np.random.default_rng(872)
    with np.load(root/'synthetic'/'runs'/'four_cubes_PS-CIE.npz') as data:
        S,original = data['network'],data['trajectory']
    basis = _Fourier((12,)*3,3,np)
    primary,reduced,diagnostics=[],[],[]
    for f,s in zip(FIT_FREQS,S):
        fx=Fixture(GRID,f)
        r=Reference(fx,s,True)
        b=r.cie()
        ref=_Frequency(b,np,np.dtype('complex64'),.1,False)
        source_only=replace(Reference(fx,s,False).cie(),incident=r.B@r.T,observed=r.obs)
        equivalent=_Frequency(source_only,np,np.dtype('complex64'),.1,False)
        equivalent.ws=ref.ws.copy()
        ref.expand(basis,None)
        equivalent.expand(basis,None)
        primary.append(ref)
        reduced.append(equivalent)
        u=rng.standard_normal(r.B.shape)+1j*rng.standard_normal(r.B.shape)
        v=ref.rec.project(u.astype(np.complex64))
        j=ref.rec.dpcs()+v
        sig=np.linalg.svd(b.receiver,compute_uv=False)
        d=dict(f=f,min_rank=int(min(ref.rec.ranks)),singular_ratio=float(sig[-1]/sig[0]),
               projected_output=float(norm(b.receiver@v)/norm(b.receiver@u)),
               tangent_change=float(rel(b.green(v),source_only.green(v))),
               dpcs_data_error=float(rel(b.receiver@ref.rec.dpcs(),r.obs)),
               mixed_source_change=float(rel(source_only.incident,r.B)),
               affine_error=float(rel(r.B+b.green(j),source_only.incident+source_only.green(j))))
        diagnostics.append(d)
        assert d['min_rank']==16 and d['tangent_change']<1e-5 and d['affine_error']<1e-5
    def first_four(model):
        x=np.full(12**3,.025,np.complex64)
        states=[x.real.copy()]
        for k in range(4):
            num=np.zeros(x.size,dtype=np.complex64)
            den=np.zeros(x.size,dtype=np.float32)
            for f in model:
                a,b,*_=f.step(x,basis,STAGES[0],False)
                num+=a
                den+=b
            target=np.where(den>0,num/np.where(den>0,den,1),6*x/(1+6*x))
            x=_material_least_squares(target,x,6,((0.,10.),(0.,0.)),np)
            states.append(x.real.copy())
        return np.array(states)
    full,alt=first_four(primary),first_four(reduced)
    n=min(len(original),len(full))
    overlap=rel(full[:n],original[:n])
    gaps=[float(rel(a,b)) for a,b in zip(alt,full)]
    assert overlap<3e-5 and max(gaps)<1e-4
    return dict(frequencies=diagnostics,per_step_relative=gaps,original_relative=float(overlap),
                wall_s=clock()-beg,cpu_s=cpu()-t0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    a=p.parse_args()
    report=run(a.root)
    write_json(HERE/'restricted.json',report)
    print(json.dumps(report,indent=2))
