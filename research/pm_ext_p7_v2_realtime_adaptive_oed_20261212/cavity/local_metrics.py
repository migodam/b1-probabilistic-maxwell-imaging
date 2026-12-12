"""Compute the exact one-parameter oracle and fine-grid field diagnostics after primary sealing."""
from common import *
from scipy.linalg import solve
from network import gamma_to_z

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def fields(m,x):
    """Reconstruct E even in the zero-contrast complement via the same dyadic Green block."""
    x=x.ravel()
    cells=np.flatnonzero(x)
    active=(3*cells[:,None]+np.arange(3)).ravel()
    pol=m._beta*np.repeat(x[cells],3)
    A=np.eye(len(active))-m._g[np.ix_(active,active)]*pol
    field=solve(A,m._b[active],check_finite=False)
    current=pol[:,None]*field
    e=m._b+m._g[:,active]@current
    z=m._feed+m._c[:,active]@current
    check=dict(state_rel=rel(e[active],field),solve_rel=rel(A@field,m._b[active]))
    return e,z,check

def one(m,x,parts,gamma,S):
    e,z,checks=fields(m,x)
    z0,dz=m.forward(x,jac=True,audit=True)
    s,ds=z_to_s(z0,dz)
    # Restrict the fine chart to coarse, piecewise constant perturbations.
    dS=ds.reshape(12,12,6,2,6,2,6,2).sum(axis=(3,5,7)).reshape(12,12,216)
    checks.update(z_rel=rel(z,z0),s_rel=rel(s,S))
    L=load_transfer(s,ACTIVE4,gamma)
    drives=(np.eye(12)-s)@L
    checks['current_rel']=rel((np.eye(12)+z)@drives,2*L)
    support=x.ravel()>=.3
    # E in the same normalized impedance and power-wave convention as the fixture.
    powers=[];traces=[];direction=[];component=[];resolution=[]
    wt=1+x.ravel()
    # Diagnostic resolution directions are one coarse-cell displacements of the sampled map.
    shifts=-2*np.array(np.gradient(x)).reshape(3,-1).T
    for start in range(0,len(gamma),16):
        sl=slice(start,start+16)
        E=(e@drives[sl]).reshape(-1,1728,3,4)
        power=(np.abs(E)**2).sum(2).mean(2)
        powers.append(power)
        block=transfer_jac(s,ds,gamma[sl])
        traces.append(np.einsum('mdq,mdq,q->m',block,block,support))
        direction.append(block@x.ravel())
        component.append(block@parts.reshape(len(parts),-1).T)
        resolution.append(block@shifts)
        if start==0:
            bilinear=-.5*m.gain*m.voxel*m._beta*np.einsum('kvci,kvcj->kijv',E,E)
            expected=upper_jac(bilinear)
            checks['field_J_rel']=rel(block,np.concatenate((expected.real,expected.imag),axis=1))
            ref=upper_jac(load(s,ACTIVE4,gamma[sl],ds)[1])
            checks['transfer_J_rel']=rel(ref,expected)
    power=np.concatenate(powers)
    response=np.concatenate(direction)
    components=np.concatenate(component)
    assert rel(components.sum(2),response)<1e-10
    # Independently impose one switched boundary in the Maxwell block system.
    loaded_z,ldz=m.loaded_volume(x,ACTIVE4,gamma_to_z(gamma[0]),jac=True,audit=True)
    test_s,test_ds=z_to_s(loaded_z,ldz)
    direct_s,direct_ds=load(s,ACTIVE4,gamma[:1],ds)
    checks.update(loaded_S_rel=rel(test_s,direct_s[0]),loaded_J_rel=rel(test_ds,direct_ds[0]))
    assert max(checks.values())<1e-8,checks
    FI=np.sum(response**2,axis=1)
    # Independent central difference with all interactions and loads retained.
    def eval_at(t):return realwave(load(z_to_s(m.forward(x*(1+t))[0])[0],ACTIVE4,gamma)[0])
    checks['FD_rel']=rel((eval_at(1e-5)-eval_at(-1e-5))/2e-5,response)
    assert checks['FD_rel']<1e-6
    weighted=power*wt[None]
    return dict(direction_FI=FI,roi_trace_FI=np.concatenate(traces),component_jac=components,
                translation_jac=np.concatenate(resolution),dS_piecewise=dS,power_map=power.astype('float32'),
                field_roi=power[:,support].mean(1),field_mean=power.mean(1),
                electric_roi=weighted[:,support].sum(1),electric_total=weighted.sum(1),
                checks=json.dumps(checks))
def diagnostic(work):
    from polish import completed_seal
    online=completed_seal(work,False)
    t=perf_counter()
    public=read(work/'public.npz')
    m=make_model('closed_modal',1.,fine=12,geometry_config=CONFIG['geometry_config'])
    (work/'diagnostics').mkdir(exist_ok=True)
    report=dict(online_sealed=online['time'],started=now(),objects={})
    for name in NAMES:
        # Never load the holdout keys in this pass.
        with np.load(work/'vault'/(name+'.npz'),allow_pickle=False) as src:
            x=src['fine_x']
            parts=src['fine_fraction']*src['level'][:,None,None,None]
        instr=read(work/'instrument'/(name+'.npz'))
        gamma=hardware_loads(public['codes'],ron=2,loss=1,tolerance=instr['tol'])
        start=perf_counter()
        info=one(m,x,parts,gamma,instr['S'])
        from envelope import enumerate_all
        envelope,errors=enumerate_all(m,x,instr['tol'],instr['S'],info,public['s0'])
        info.update(envelope)
        report['objects'][name]=dict(seconds=perf_counter()-start,**json.loads(str(info['checks'])),**errors)
        write_npz(work/'diagnostics'/(name+'.npz'),**info)
        progress(f'{name} field tangent checked')
    report.update(wall_s=perf_counter()-t,complete=now())
    write_json(work/'field_check.json',report)
if __name__=='__main__':diagnostic(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
