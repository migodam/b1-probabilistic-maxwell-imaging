"""Independent arithmetic replay of all recorded selections and both detector errors."""
from grade import *
from readback import vectors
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
    inputs=vectors()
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
        def residual(z,sig):
            r=(z-triangle(observed)).ravel()/sig
            return np.r_[r.real,r.imag]
        def cost_norm(r,k):
            assert k==0
            return float(r@r)
        for j,arm in enumerate(arms):
            row=scores[obj,arm]
            fv=lambda k:float(row[k])
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            trace,qps,cost,info=json.loads(str(x['trace_json']))
            source,lam,amplitude,dipole=receipt['lock']['policy'][arm]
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
            assert source==arm and not dipole
            assert np.array_equal(cold['chi_diag'],x['chi_diag'])
            assert x['innovations'].shape==x['secants'].shape
            if source in ('B','N','I'):
                assert (info['seed'],info['parameters'],info['steps'])==(5121264,3745,64)
                assert x['field_weights'].shape==(3745,)
                if source in ('B','I'):
                    active=np.flatnonzero((x['m0']>0.)&(x['m0']<4.))
                    assert np.array_equal(active,x['metric_ids'])
                    assert x['metric_path'].shape==(65,4)
                    assert x['metric_coarse'].shape==(65,216)
                    assert x['metric_error'].shape==(65,len(active),8)
                    assert np.isfinite(x['metric_grad']).all()
                    assert x['metric_trace']>=0.
                    pth=x['metric_path']
                    close('objective',pth[:,0]+pth[:,1 if source=='B' else 2],pth[:,3])
                    if source=='B':
                        twin=read_npz(OUTPUT/f'{obj}_I.npz',['metric_coarse','metric_error','metric_trace','metric_path'])
                        for key in ('metric_coarse','metric_error'):
                            assert np.array_equal(twin[key][0],x[key][0])
                        assert np.array_equal(twin['metric_trace'],x['metric_trace'])
                        assert np.array_equal(twin['metric_path'][0,:3],x['metric_path'][0,:3])
            if source=='C0':
                assert np.array_equal(x['guide'],x['u0'])
            else:
                assert lam==8. and amplitude==1. and min(x['guide'])>=0. and max(x['guide'])<=4.
                mean=x['m0']
                close('original_metric',x['fit_diag'],x['chi_diag'])
                raw=x['raw_guide']
                assert raw.min()>=0 and raw.max()<=4.
                if source=='D':
                    grid=np.clip((np.arange(12)+.5)/2.-.5,0.,5.)
                    W=np.maximum(0.,1.-abs(grid[:,None]-np.arange(6)[None,:]))
                    direct=np.einsum('ai,bj,ck,ijk->abc',W,W,W,mean.reshape(6,6,6),optimize=True).ravel()
                    close('trilinear',direct,raw)
                # KKT for a projection onto one box with a fixed within-block sum.
                g=x['guide'][GROUP];r=(raw-x['guide'])[GROUP]
                free=(g>1.e-10)&(g<4.-1.e-10)
                shift=(free*r).sum(1)/np.maximum(free.sum(1),1)
                mixed=free.any(1)
                if mixed.any():close('projection',np.clip(raw[GROUP][mixed]-shift[mixed,None],0.,4.),g[mixed],atol=2.e-9)
                for b in np.where(~mixed)[0]:
                    lo=np.max(r[b][g[b]<1.e-10],initial=-np.inf)
                    hi=np.min(r[b][g[b]>4.-1.e-10],initial=np.inf)
                    assert lo<=hi+1.e-8
            assert np.array_equal(x['x'],x['m0'])
            close('guide_means',means(x['guide']),x['m0'])
            fixed=(x['m0']==0.)|(x['m0']==4.)
            before=last=None
            transitions=0
            detail_q=[q for q in qps if q['stage']=='details']
            assert len(detail_q)==len(x['candidates'])
            for candidate in x['candidates']:
                close('candidate_mean',means(candidate),x['m0'])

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
                        if fixed.any():close('support_limit',v[GROUP[fixed]],x['u0'][GROUP[fixed]])
                        k=t['iteration']
                        entry=detail_q[k]
                        assert entry['history']==transitions
                        assert entry['dipole']==dipole
                        assert entry['candidate_alpha']>=1.e-4
                        close('candidate_replay',v,last+t['alpha']*(x['candidates'][k]-last))
                        close('alpha',t['alpha'],entry['candidate_alpha']*(.25**t['attempt']))
                        assert abs(v-last).max()<=.8+1.e-10
                        c1,c2=energy(last),energy(v)
                        counts['alpha_tries']+=1
                        counts['backtracks']+=int(t['attempt']>0)
                    use=0
                    close('before',t['before'],cost_norm(old_r,use)+c1,atol=1e-7)
                    close('after',t['after'],cost_norm(r,use)+c2,atol=1e-7)
                    raw=t['sse']<before['sse']
                    merit=t['after']<t['before']
                    expected=not t['late'] and raw and merit
                    counts[name+'_ok']+=int(expected)
                    counts[name+'_raw_reject']+=int(not raw)
                    counts[name+'_cost_reject']+=int(not merit)
                assert t['accepted']==expected
                if expected:
                    if n==12 and kind!='transfer':
                        e=x['innovations'][transitions];lin=x['secants'][transitions]
                        close('secant',r-old_r,lin+e,atol=2.e-9)
                        assert t['transition']==transitions+1
                        close('remainder_norm',t['remainder_norm'],np.linalg.norm(e))
                        close('secant_norm',t['secant_norm'],np.linalg.norm(lin))
                        transitions+=1
                    last=v;before=t;old_r=r
            assert transitions==len(x['innovations'])
            assert transitions==info['anchor_steps']+cost['accepted_detail']
            totals['transitions']+=transitions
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
                    assert (k['kkt']<=1.e-5 or cost['stop']=='quadratic_kkt') and k['mass_error']<1.e-9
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
    result=dict(at_epoch_s=epoch(),wall_s=clock()-start,cpu_s=cpu()-c,count=len(scores),totals=dict(totals),max_gap=metrics)
    write_json(BASE/'verification.json',as_json(result))
    print(result)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
