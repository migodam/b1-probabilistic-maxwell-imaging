"""Independent field, chart, decision and held-wave replay. Requires a complete seal."""
from core import *
from scipy.linalg import solve
from score_window import save_csv, Holdouts
from network import upper_jac
from design import material
from score import ld
from scipy.linalg import cho_factor,cho_solve


def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))


def current_fields(model,x,gamma):
    """All voxels, including zero-contrast cells, with 12 physical current RHSs."""
    v=model.model
    a=np.eye(648)-v._g*(v._beta*np.repeat(x.ravel(),3))
    e=solve(a,v._b,check_finite=False)
    z=v._feed+v._c@((v._beta*np.repeat(x.ravel(),3))[:,None]*e)+model.offset
    s=z_to_s(z)[0]
    L=load_transfer(s,ACTIVE4,gamma)
    drives=(np.eye(12)-s)@L
    E=(e@drives).reshape(-1,216,3,4)
    coef=-.5*v.gain*v.voxel*v._beta
    idx0,idx1=UP
    J=coef*np.einsum('kvci,kvcj->kijv',E,E,optimize=True)[:,idx0,idx1]
    z0,dz=model.forward(x,jac=True)
    s0,ds0=z_to_s(z0,dz)
    original=upper_jac(load(s0,ACTIVE4,gamma,ds0)[1])
    real_j=transfer_jac(s,ds0,gamma)
    truth=np.concatenate((J.real,J.imag),axis=1)
    errors=dict(state_rel=rel(a@e,v._b),impedance_rel=rel(z,z0),current_rel=rel((np.eye(12)+z)@drives,2*L),
                field_tangent_rel=rel(J,original),component_tangent_rel=rel(real_j,truth))
    assert max(errors.values())<1e-9
    intensity=(abs(E)**2).sum(axis=2).mean(axis=2)
    return intensity,truth,errors


def summarize_chart(model,x,ids,alt,sigma,P,gamma):
    """Same observed prefix. Compare CL next four to empty design with that prefix removed."""
    pre=len(ids)-4
    indices=np.r_[ids,alt]
    energy,J,errors=current_fields(model,x,gamma[indices])
    J=J/sigma
    obs=J[:pre].reshape(-1,216)
    Q=P+obs.T@obs
    update=np.array([block.T@block for block in J[pre:].reshape(2,80,216)])
    cov=cho_solve(cho_factor(Q,check_finite=False),np.eye(216),check_finite=False)
    before=np.diag(cov)
    e=energy[pre:].reshape(2,4,216).mean(axis=1)
    share=e/e.sum(axis=1,keepdims=True)
    gradient=np.linalg.norm(np.gradient(x.reshape(6,6,6)),axis=0).ravel()
    roi=np.argsort(-gradient,kind='stable')[:54]
    uncertain=np.argsort(-before,kind='stable')[:54]
    result=dict(**errors,tv_share=.5*abs(share[0]-share[1]).sum())
    maps=dict(x=x,variance=before)
    for idx,policy in enumerate(('cl','empty')):
        post=cho_solve(cho_factor(Q+update[idx],check_finite=False),np.eye(216),check_finite=False)
        drop=before-np.diag(post)
        assert drop.min()>-1e-10
        result['gain_'+policy]=ld(Q+update[idx])-ld(Q)
        result['trace_drop_'+policy]=drop.sum()/before.sum()
        result['edge_share_'+policy]=share[idx,roi].sum()
        result['edge_drop_'+policy]=drop[roi].sum()/before[roi].sum()
        result['uncertain_share_'+policy]=share[idx,uncertain].sum()
        result['uncertain_drop_'+policy]=drop[uncertain].sum()/before[uncertain].sum()
        maps['power_'+policy]=e[idx]
        maps['var_drop_'+policy]=drop
    return result,{k:v.reshape(6,6,6) for k,v in maps.items()}


def validate_dev(config):
    m=make_model('closed_modal',geometry_config=config['geometry_config'])
    model=EmptyCalibratedModel(m,np.zeros((12,12)))
    x=material(m,-1).ravel()
    gamma=hardware_loads(candidate_codes([]),ron=2,loss=1)
    _,J,err=current_fields(model,x,gamma[:12])
    rng=np.random.default_rng(SEED+5)
    v=rng.normal(size=x.shape)
    v[x<1e-3]=0
    v/=np.linalg.norm(v)
    def f(t):
        y=upper(load(z_to_s(model.forward(x+t*v)[0])[0],ACTIVE4,gamma[:12])[0])
        return np.concatenate((y.real,y.imag),axis=1)
    err['central_fd_rel']=rel((f(1e-4)-f(-1e-4))/(2e-4),J@v)
    assert err['central_fd_rel']<1e-6
    P=prior(model)
    n=[0,1,2,3,4]
    Z=J/.0003
    use,gains=greedy(Z,P,n,4)
    for t in range(4):
        used=use[:len(n)+t]
        basis=Z[used].reshape(-1,216)
        base=P+basis.T@basis
        expected=[ld(base+j.T@j)-ld(base) if i not in used else -np.inf for i,j in enumerate(Z)]
        assert use[len(used)]==np.argmax(expected)
        err['ld_rel_max']=max(err.get('ld_rel_max',0),abs(gains[t]-max(expected)))
    assert err['ld_rel_max']<1e-8
    return err


def audit(work,output):
    start=perf_counter()
    output.mkdir(parents=True,exist_ok=True)
    seal=json.loads((work/'seal.json').read_text())
    legal=read(work/'public.npz')
    assert seal['files']==[key(*j[1:]) for j in jobs(legal['objects'])]
    cfg=json.loads((work/'config.json').read_text())
    model=build_model(cfg,legal)
    P=prior(model)
    gamma=legal['gamma']
    truth=read(work/'scoring.npz')['truth']
    hold=Holdouts(cfg,read(work/'prediction_geometry.npz'))
    replay={'dev':validate_dev(cfg),'h1_max_abs':0.,'h2_max_abs':0.,'prefix_rel_x':0.,'gain_abs_max':0.,
            'fit_wave_abs_max':0.,'n_endpoint_replays':0,'n_adaptive_steps':0}
    records=[]
    fields={}
    for i,target,snr,k,budget,arm in jobs(legal['objects']):
        name=key(target,snr,k,budget,arm)
        path=work/'predictions'/(name+'.npz')
        data=read(path)
        x=data['x']
        s=z_to_s(model.forward(x)[0])[0]
        assert np.isfinite(s).all()
        replay['fit_wave_abs_max']=max(replay['fit_wave_abs_max'],float(abs(s-data['S']).max()))
        h1,h2=hold.waves(np.ascontiguousarray(x,dtype=np.float64).tobytes())
        for label,values in (('h1',h1),('h2',h2)):
            err=float(np.max(abs(data[label]-values)))
            replay[label+'_max_abs']=max(replay[label+'_max_abs'],err)
            np.testing.assert_allclose(values,data[label],rtol=1e-9,atol=1e-12)
        replay['n_endpoint_replays']+=1
        if arm!='cl':
            continue
        paid=read(work/'predictions'/(key(target,snr,k,budget,'empty_pad')+'.npz'))
        sigma=float(json.loads(str(data['receipt']))['sigma'])
        ids=data['code_ids']
        x0=.12
        for t,cost in enumerate(json.loads(str(data['decisions']))):
            n=cost['obs']
            compare,estimate,rec=step(model,P,gamma,list(ids[:n]),data['train'][:n],sigma,x0)
            np.testing.assert_array_equal(compare,ids[:n+4])
            replay['prefix_rel_x']=max(replay['prefix_rel_x'],rel(estimate,data['trajectory'][t]))
            replay['gain_abs_max']=max(replay['gain_abs_max'],abs(rec['gain']-cost['gain']))
            replay['n_adaptive_steps']+=1
            x0=estimate
            if k!=24:
                continue
            skip=set(ids[:n])
            alt=[a for a in paid['code_ids'] if a not in skip][:4]
            assert len(alt)==4
            for chart,x0chart in [('estimated',estimate),('true',truth[i].ravel())]:
                vals,maps=summarize_chart(model,x0chart,ids[:n+4],alt,sigma,P,gamma)
                if chart=='estimated':
                    replay['gain_abs_max']=max(replay['gain_abs_max'],float(abs(vals['gain_cl']-cost['gain'])))
                tag=f'{target}__s{snr}__n{n}__{chart}'
                for label,m in maps.items():
                    fields[tag+'__'+label]=m
                records.append(dict(target=target,snr=snr,k=k,budget_s=budget,prefix=n,chart=chart,
                                    next_empty=' '.join(map(str,alt)),next_cl=cost['next_codes'],**vals))
        print('Checked',name,flush=True)
    assert replay['fit_wave_abs_max']<1e-10
    assert replay['gain_abs_max']<1e-7 and replay['prefix_rel_x']<1e-6
    assert replay['n_endpoint_replays']==300 and replay['n_adaptive_steps']==120
    save_csv(output/'field_metrics.csv',records)
    write_npz((work if output.resolve()==HERE else output)/'field_maps.npz',**fields)
    replay['wall_s']=perf_counter()-start
    write_json(output/'audit.json',replay)
    print(json.dumps(replay,indent=2),flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='dev':
        print(validate_dev({'geometry_config':json.loads((BASE/'config_closed_modal_dual.json').read_text())}))
    else:
        audit(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
