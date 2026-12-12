"""Independent arithmetic replay of all recorded selections and both detector errors."""
from grade import *
from readback import vectors
from tolerance import response_matrix,STD
from scipy.linalg import cho_factor,cho_solve
def check_derivative(S,code,gamma,sigma0):
    # The finite-difference reference perturbs each RLC factor separately.
    A=response_matrix(S,code,gamma)*STD/sigma0
    z=np.ones((8,3,3))
    active=ACTIVE[4]
    def measure(u):
        G=loads(code,ron=2.,loss=2.,tolerance=u)
        a,b=np.triu_indices(4)
        v=load(S,active,G)[0][:,a,b].ravel()
        return np.r_[v.real,v.imag]*STD/sigma0
    step=2.e-5
    D=np.empty_like(A)
    for index in range(72):
        delta=np.zeros_like(z)
        delta.flat[index]=step
        D[:,index]=(measure(z+delta)-measure(z-delta))/(2.*step)
    err=np.linalg.norm(A-D)/np.linalg.norm(A)
    assert err<1.e-7
    return A,err


def repeat(z):return np.kron(z.reshape(6,6,6),np.ones((2,2,2))).ravel()
def means(z):return z.reshape(6,2,6,2,6,2).mean((1,3,5)).ravel()
def penalty(v):
    x=v.reshape(6,6,6)
    return np.sum((x/.75)**2)+sum(np.sum((np.diff(x,axis=k)/.55)**2) for k in range(3))
def triangle(z):
    a,b=np.triu_indices(4)
    return z[...,a,b]
def rm(z):return float(np.linalg.norm(z)/np.sqrt(z.size))

def run():
    start=clock();c=cpu()
    receipt,p,mat=sealed()
    summary=read_json(BASE/'summary.json')
    assert summary['score_epoch_s']>=receipt['forecast_at_epoch_s']
    arms=receipt['arms']
    truth=protected()
    points=[];inputs=vectors()
    bare=read_npz(OUTPUT/'bare.npz')
    scores={(r['object_id'],r['arm']):r for r in csv_rows('scores.csv')}
    assert len(scores)==len(receipt['rows'])
    metrics={};stage=[];totals=Counter()
    a=ACTIVE[4]
    pas=np.setdiff1d(np.arange(12),a)
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    s0=contract()['conditions'][KEY]['thermal_sigma']
    sc=np.hypot(s0,contract()['conditions'][KEY]['model_sigma'])
    def close(key,v,w,atol=1e-9,rtol=1e-11):
        v=np.asarray(v);w=np.asarray(w)
        gap=float(np.max(abs(v-w)))
        metrics[key]=max(gap,metrics.get(key,0.))
        assert np.allclose(v,w,atol=atol,rtol=rtol),(obj,arm,key,gap)
    for i,obj in enumerate(OBJECTS):
        observed,gamma,code=inputs[i]
        cold=read_npz(OUTPUT/f'{obj}_C0.npz')
        network=read_npz(OUTPUT/f'{obj}_N.npz',['raw_guide'])['raw_guide']
        A,gap=check_derivative(cold['open0'],code,gamma,s0)
        values=np.maximum(0.,np.linalg.eigvalsh(A.T@A))
        chol=cho_factor(np.eye(72)+A.T@A,lower=True)
        points.append(dict(object_id=obj,panel=group(i),relative_directional_gap=gap,
             rank=int(np.sum(values>max(values)*1e-12)),effective_rank=float(np.sum(values/(1.+values))),
             sigma_prediction=float(np.linalg.norm(A)/20.)))
        def residual(z,sig):
            r=(z-triangle(observed)).ravel()/sig
            return np.r_[r.real,r.imag]
        def covariance_norm(r,use):
            b=A.T@r
            return float(r@r-b@cho_solve(chol,b) if use else r@r)
        for j,arm in enumerate(arms):
            row=scores[obj,arm]
            fv=lambda k:float(row[k])
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            trace,qps,cost,info=json.loads(str(x['trace_json']))
            source,lam,amplitude,white=receipt['lock']['policy'][arm]
            assert np.array_equal(cold['x'],x['m0']) and np.array_equal(x['u0'],cold['u'])
            assert np.array_equal(cold['y'],x['y0'])
            assert np.array_equal(cold['probes6'],x['probes6'])
            assert np.array_equal(cold['probes12'],x['probes12'][:len(cold['probes12'])])
            assert np.array_equal(x['u'],p['u'][i,j].ravel()) and np.array_equal(x['x'],p['x'][i,j].ravel())
            assert np.array_equal(x['y'],mat['fit'][i,j])
            close('averages',means(x['u']),x['x'])
            assert np.array_equal(x['x']>=.35,x['m0']>=.35)
            assert np.array_equal(cold['open0'],x['open0'])
            assert np.array_equal(cold['waves'],x['waves'][:len(cold['waves'])])
            close('open_fit',load(x['open_final'],a,gamma)[0],x['y'])
            close('open_anchor',load(x['open0'],a,gamma)[0],x['y0'])
            close('white_anchor',fv('base_weighted_sse'),covariance_norm(residual(triangle(x['y0']),s0),white),atol=1.e-7)
            close('white_final',fv('weighted_sse'),covariance_norm(residual(triangle(x['y']),s0),white),atol=1.e-7)
            if source in ('P','B'):
                assert np.array_equal(network,x['raw_guide'])
                assert (info['seed'],info['parameters'],info['steps'])==(5121264,3745,64)
            if source in ('Z','C0'):assert np.array_equal(x['guide'],x['u0'])
            assert np.array_equal(x['x'],x['m0'])
            if source in ('B','D'):
                close('guide',x['guide'],x['u0']+amplitude*(x['raw_guide']-x['u0']))
            close('guide_means',means(x['guide']),x['m0'])
            before=last=None
            counts=Counter()
            sizes=Counter()
            def energy(u):
                return lam*np.sum((u-x['guide'])**2)
            assert len(trace)==len(x['waves'])
            for trial_no,t in enumerate(trace):
                n=t['n'];kind=t['stage']
                v=x['probes'+str(n)][sizes[n]]
                sizes[n]+=1;totals['probes']+=1
                assert np.min(v)>=0. and np.max(v)<=4. and t['pde']<=1.e-7 and t['sv']<=1.+1e-8
                assert t['late']==(t['charged_s']>180.)
                totals['late']+=int(t['late'])
                close('trial_sse',t['sse'],200.*(t['fit_rms']/(s0 if n==12 else sc))**2,atol=1e-7)
                r=residual(x['waves'][trial_no],s0 if n==12 else sc)
                close('stored_raw',r@r,t['sse'],atol=1.e-7)
                if kind in ('start','transfer'):
                    expected=True
                    assert not t['late']
                    if kind=='transfer':close('transfer',v,repeat(last))
                else:
                    name='detail' if kind=='details' else 'mean'+str(n)
                    counts[name+'_probes']+=1
                    if kind=='mean':
                        m1=means(last) if n==12 else last
                        m2=means(v) if n==12 else v
                        c1,c2=penalty(m1),penalty(m2)
                        if n==12:close('piecewise',v,repeat(m2))
                    else:
                        close('fixed_probe',means(v),x['m0'])
                        close('weighted_trial',t['weighted_sse'],covariance_norm(r,white),atol=1.e-7)
                        c1,c2=energy(last),energy(v)
                        counts['alpha_tries']+=1
                        counts['backtracks']+=int(t['attempt']>0)
                    use=kind=='details' and white
                    close('before',t['before'],covariance_norm(old_r,use)+c1,atol=1e-7)
                    close('after',t['after'],covariance_norm(r,use)+c2,atol=1e-7)
                    raw=t['sse']<before['sse']
                    merit=t['after']<t['before']
                    expected=not t['late'] and raw and merit
                    counts[name+'_ok']+=int(expected)
                    counts[name+'_raw_reject']+=int(not raw)
                    counts[name+'_cost_reject']+=int(not merit)
                assert t['accepted']==expected
                if expected:last=v;before=t;old_r=r
            assert np.array_equal(last,x['u']) and before['charged_s']<=180.
            assert sizes[6]==len(x['probes6']) and sizes[12]==len(x['probes12'])
            assert len(qps)>0
            for trial in trace:
                if trial['stage']=='mean':
                    entry=[q for q in qps if q['stage']=='mean'+str(trial['n']) and
                           q['iteration']==trial['iteration'] and q['attempt']==trial['attempt']]
                    assert len(entry)==1 and entry[0]['mu']==trial['mu']
                if trial['stage']=='details':
                    entry=[q for q in qps if q['stage']=='details' and q['iteration']==trial['iteration']]
                    assert len(entry)==1 and entry[0]['damp']==(8.,2.,.5)[trial['iteration']]
            for k in qps:
                totals['quadratics']+=1
                if k['stage']=='details':
                    assert k['kkt']<=1.e-5 and k['mass_error']<1.e-9
                    totals['detail_qps']+=1
                else:assert k['kkt_rel']<=1.e-8
            close('original_rms',fv('original_rms'),rm(triangle(x['y']-observed)))
            close('original_sse',fv('original_sse'),np.linalg.norm(triangle(x['y']-observed))**2/s0**2)
            for prefix,z,t in [('',p['x'][i,j],truth['truth'][i]),('fine_',p['u'][i,j],truth['truth_fine'][i])]:
                inside=t>=.35;filled=z>=.35
                close(prefix+'rel_l2',fv(prefix+'rel_l2'),np.linalg.norm(z-t)/np.linalg.norm(t))
                close(prefix+'iou',fv(prefix+'iou'),np.count_nonzero(inside&filled)/max(1,np.count_nonzero(inside|filled)))
                close(prefix+'inside_rel_l2',fv(prefix+'inside_rel_l2'),np.linalg.norm((z-t)[inside])/np.linalg.norm(t[inside]))
                close(prefix+'bg_rms',fv(prefix+'bg_rms'),rm(z[~inside]))
                close(prefix+'volume_ratio',fv(prefix+'volume_ratio'),filled.sum()/inside.sum())
            b1=bare['s1'][i,j][np.ix_([12,13],a)]
            AA,AP,PA,PP=[bare['s2'][i,j][np.ix_(b,c)] for b,c in ((a,a),(a,pas),(pas,a),(pas,pas))]
            b2=np.stack([AA+(AP*g)@np.linalg.solve(np.eye(8)-PP*g,PA) for g in p['gamma'][i]])
            close('h1_readout',b1,p['h1'][i,j],atol=1.e-11)
            close('h2_readout',b2,p['h2'][i,j],atol=1.e-11)
            for g,z in [('h1',b1-truth['h1_raw'][i]),('h2',triangle(b2-truth['h2_raw'][i]))]:
                close(g,fv(g),rm(z)/scale)
            close('charged_s',fv('charged_s'),fv('fit_solver_s')+fv('bare_s')+fv('code_s')+receipt['setup_s']+receipt['design_s'])
            assert (row['eligible']=='True')==(fv('charged_s')<=210. and fv('selected_s')<=180. and fv('kkt_detail')<=1.e-5 and fv('mean_error')<1.e-9)
            stage.append(dict(object_id=obj,arm=arm,panel=group(i),stop=row['stop'],**{st+'_'+k:counts[st+'_'+k]
                    for st in ('mean6','mean12','detail') for k in ('ok','probes','raw_reject','cost_reject')},
                backtracks=counts['backtracks'],interval_norm=np.linalg.norm(x['x']-x['m0'])))
    save_csv(BASE/'stages.csv',stage)
    save_csv(BASE/'finite.csv',points)
    result=dict(at_epoch_s=epoch(),wall_s=clock()-start,cpu_s=cpu()-c,count=len(scores),totals=dict(totals),max_gap=metrics)
    write_json(BASE/'verification.json',as_json(result))
    print(result)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
