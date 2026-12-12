"""Diagnostics on the fixed input package and stored predictions. No scoring data."""
from fit import *
from pathlib import Path
import csv
def difference(a,b):
    return float(t.linalg.vector_norm(a-b)/t.linalg.vector_norm(b).clamp_min(1e-15))
def geometric_check(pack):
    g=Compact(12)
    g.lat=lattice(12)
    case=sorted(pack.glob('u*.npz'))[0]
    with np.load(case) as data,np.load(pack/'design.npz') as design:
        w=Waves(g,data['coded_70'],float(data['coded_sigma_70']),design['gamma'][:4],design['background_s'][:4])
    tests=[]
    for i in (77,85,91):
        family,vec=list(seeds())[i]
        v=tensor(vec,t.float32)
        lo,hi,scale=metadata(family)
        direction=tensor(np.random.default_rng(i).normal(size=len(v)),t.float32)
        direction/=t.linalg.vector_norm(direction)
        v+=.023*scale*direction
        x=field((family,v),g)
        state=g.fields(x,4)
        tx=derivative(family,v,g.lat,12,scale)
        r,J,metric=w.tangent_small(x,state,tx,0.,None)
        h=.006
        dv=direction*scale
        s=[g.fields(field((family,v+sign*h*dv),g),4) for sign in (1,-1)]
        fd=realpair((w.physical(s[0])-w.physical(s[1]))/(2*h)).flatten()
        err=difference(J@dv,fd)
        tests.append(dict(family=family,index=i,derivative_relative=err,step=h))
    return tests
def one_step(p,g,w,x,state,mesh,tau,loaded):
    family,v=p
    lo,hi,scale=metadata(family)
    tx=derivative(family,v,g.lat,g.n,scale)
    w.g=g
    if tau:w.prepare(g,loaded)
    r,J,metric=w.tangent_small(x,state,tx,tau,mesh)
    J=J*scale
    H=J.mT@J
    grad=J.mT@r
    diag=H.diagonal().clone()
    H.diagonal().add_(.12*diag.clamp_min(.02*diag.mean()+1e-9)+1e-5)
    h=t.linalg.solve(H,-grad)
    h/=t.maximum(h.abs().amax(),tensor(1.))
    v2=(v+scale*h).clamp(lo,hi)
    return field((family,v2),g)-x,metric[-1]
def anchor(pack,root,cases):
    g=Compact(16)
    g.lat=lattice(16)
    a=Compact(12)
    a.lat=lattice(12)
    result=[]
    for key in cases:
        start=clock()
        with np.load(pack/(key+'.npz')) as data,np.load(pack/'design.npz') as design:
            w=Waves(g,data['coded_70'],float(data['coded_sigma_70']),design['gamma'][:4],design['background_s'][:4])
        data=json.loads((root/'runs'/(key+'_common.json')).read_text())
        score,family,vector,branch=data['kept'][0]
        p=family,tensor(vector,t.float32)
        x=field(p,g)
        st=g.fields(x,4)
        miss=w.physical(st)-w.physical(a.fields(field(p,a),4))
        props=[]
        for grid,tau,loaded in [(None,0.,False),(miss,0.,False),(miss,3.,False),(miss,3.,True)]:
            step,atten=one_step(p,g,w,x,st,grid,tau,loaded)
            props.append(step)
        out=dict(ident=key,family=family,branch=branch,n=16,nf=4,mu=.12,delta_mesh=difference(props[1],props[0]),
              delta_wave=difference(props[2],props[1]),delta_port=difference(props[3],props[2]),
              relative_mismatch= float(t.linalg.vector_norm(miss)*w.sigma/np.sqrt(w.delta.sum())),
              min_rank_weight=float(((1.-atten)**2).min()),HV_error=w.saved['wave_basis']['HV_error'],seconds=clock()-start)
        result.append(out)
        print(out,flush=True)
    return result
def doublecheck(pack,root,cases):
    import cupy as cp
    import held_audit as audit
    from contract import held_probe_response
    with np.load(pack/'design.npz') as data:codes=data['gamma']
    models=[Fixture(FINE,f,held=True,fine=True) for f in FREQUENCIES]
    result=[]
    for ident in cases:
        start=clock()
        name=ident+'_Mesh-Port.npz'
        with np.load(root/'predictions'/'full'/name) as pred:
            x=pred['x']
            waves=[audit.solve(fi,x) for fi in models]
            h1=np.stack([held_probe_response(z[0],c) for z,c in zip(waves[:4],codes)])
            h2=coded(waves[4][0][:16,:16],codes[4])
            with np.load(root/'runs'/name) as raw:
                reference=raw['scat'][int(pred['selected'])]
            row=dict(ident=ident,dimensions=int(np.count_nonzero(x)*3),
                state=max(z[1] for z in waves),H1=audit.rel(h1,pred['h1']),H2=audit.rel(h2,pred['h2']),
                S=audit.rel(np.array([z[0][:16,:16] for z in waves[:4]]),reference),seconds=clock()-start)
            result.append(row)
            print(row,flush=True)
        cp.get_default_memory_pool().free_all_blocks()
        write_json(root/'replay.json',result)

if __name__=='__main__':
    tag=sys.argv[1]
    pack=ART/'train'/tag
    root=ART/tag
    receipt=json.loads((root/'sealed.json').read_text())
    for p,h in receipt['files'].items():assert digest(root/p)==h
    start=clock()
    deriv=geometric_check(pack)
    print(deriv,flush=True)
    pts=anchor(pack,root,receipt['cases'])
    write_json(root/'assurance.json',dict(derivative=deriv,anchors=pts,elapsed=clock()-start))
    del pts
    t.cuda.empty_cache()
    if '--double' in sys.argv:
        doublecheck(pack,root,receipt['cases'][::3])
    print('assurance complete',clock()-start,flush=True)
