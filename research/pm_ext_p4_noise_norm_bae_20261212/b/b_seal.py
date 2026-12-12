"""Verify on legal inputs, predict local risk, then close all fit endpoints. No vault or holdouts."""
from b_fit import *
import csv

def write_csv(dest,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(dest,'w',newline='') as fp:
        wr = csv.DictWriter(fp,keys)
        wr.writeheader()
        wr.writerows(rows)

def difference(u,v):
    return float(np.linalg.norm(u-v)/max(np.linalg.norm(v),1e-20))

def chart_shift(chart,d):
    step = d[:36]+1j*d[36:]
    return Chart(chart.a+np.einsum('i,ijk->jk',step[:10],BAS),
                 chart.k+step[20:].reshape(4,4),
                 chart.q+np.einsum('i,ijk->jk',step[10:20],BAS))

def check_geometry(p,i,plane,S,eta,gamma,rng):
    a,g,codes = p['active'],p['gamma_characterized'][i],p['codes']
    q = load(S,a,g)[0]
    gdir = rng.standard_normal(48)
    hdir = rng.standard_normal(72)
    def wave(S,z,d):
        h = bridge.WavePlane(chart_shift(plane.chart,d),plane.off_board,plane.anchor_admittance)
        return inv._real(upper(h.predict(load(S,a,corrected(g,codes,z))[0])[0]))
    def diff(f,t):
        return (f(t)-f(-t))/(2*t)
    gref = diff(lambda t:wave(S,t*gdir,0*hdir),1.e-4)
    href = diff(lambda t:wave(S,0*gdir,t*hdir),1.e-6)
    j = chart_jac(plane.chart,y_at_plane(plane,q))
    jb = chart_jac(plane.chart,p['p_loads_declared'])/p['calibration_sigma_real']
    je = j @ np.linalg.solve(jb.T @ jb,j.T)
    s = float(np.hypot(p['target_sigma_real'],p['model_sigma_real']))
    cov = s*s*np.eye(len(gamma))+eta@eta.T+gamma@gamma.T
    wf = whitening('fgls',s,eta,gamma)(np.eye(len(gamma)))
    errors = dict(fd_gamma=difference(gamma@gdir,gref),fd_chart=difference(j@hdir,href),
             fisher_error=difference(eta@eta.T,je),white_error=difference(wf@cov@wf.T,np.eye(len(gamma))))
    assert max(errors.values())<1.e-5,errors
    return errors

def local_inverse(A,W,R):
    wa = W(A)
    gram = wa.T@wa + R.T@R
    return cho_solve((np.linalg.cholesky(gram),True),wa.T @ W(np.eye(len(A))),check_finite=False)

def forecast(model,i):
    case='switch_error_16'
    p=packet(case)
    vals,receipt=read(case,i,'fgls')
    if receipt['prefix_fallback']:
        vals,_=read(case,i,'fgls',True)
    x=vals['warm_x']
    active=(x>1e-6)&(x<4-1e-6)
    S,dS = inv._scattering(model,x,True)
    np.testing.assert_allclose(S,vals['warm_S'],rtol=1e-10,atol=1e-12)
    plane,_=bridge._fit_native_plane(p,i)
    g,a=p['gamma_characterized'][i],p['active']
    q,dq=load(S,a,g,dS)
    J=real_rows(upper_jac(plane.predict(q,dq)[1]))[:,active]
    R=inv._material_problem(model,.12,(0.,4.),.75,.55)[-1][:,active]
    eta,sv=eta_factor(p,plane,q)
    gamma=gamma_jac(S,a,g,p['codes'],plane,q)
    rng=np.random.default_rng(2612127000+i)
    err=check_geometry(p,i,plane,S,eta,gamma,rng)
    th=float(p['target_sigma_real'])
    sig=float(np.hypot(th,p['model_sigma_real']))
    # Local matched-grid, no prior, identifiable signal subspace. Same 512 random draws.
    u,s,_=np.linalg.svd(J,full_matrices=False)
    d=int(np.sum(s>th))
    A=u[:,:d]*s[:d]
    eps=rng.standard_normal((len(J),512))*th
    signal=np.linalg.norm(x)
    wave_norm=np.sqrt(len(J))*th
    rec=dict(object_id=str(p['objects'][i]),free=int(active.sum()),visible=d,jb_condition=sv[0]/sv[-1],
             prior_x_norm=signal,eta_wave_sigma=np.linalg.norm(eta)/wave_norm,
             gamma_wave_sigma=np.linalg.norm(gamma)/wave_norm,**err)
    for arm in ['restart','fgls']:
        W=whitening(arm,sig,eta,gamma)
        K=local_inverse(J,W,R)
        K0=local_inverse(A,W,np.empty((0,d)))
        rec[arm+'_heat_unbiased_variance']=th**2*np.sum(K0**2)
        rec[arm+'_heat_unbiased_mc']=np.linalg.norm(K0@eps)**2/eps.shape[1]
        rec[arm+'_heat_map_variance']=th**2*np.sum(K**2)
        rec[arm+'_map_gamma_rms_rel']=np.linalg.norm(K@gamma)/signal
        rec[arm+'_map_eta_rms_rel']=np.linalg.norm(K@eta)/signal
        rec[arm+'_map_gamma_rms_abs']=np.linalg.norm(K@gamma)
    for tag in ['unbiased_variance','unbiased_mc','map_variance']:
        rec[tag+'_ratio']=rec['fgls_heat_'+tag]/rec['restart_heat_'+tag]
    slope=[]
    for phase in [0,.5,1,1.375,1.5,2,2.5,3]:
        G=np.c_[gamma[:,:24],gamma[:,24:]*(phase/2)]
        K=local_inverse(J,whitening('restart',sig,eta,G),R)
        rel=np.linalg.norm(K@G)/signal
        slope.append(dict(object_id=rec['object_id'],phase_cap_deg=phase,amp_cap=.005,
             switch_wave_sigma=np.linalg.norm(G)/wave_norm,
             instrument_wave_sigma=np.linalg.norm(np.c_[G,eta])/wave_norm,
             switch_rms_rel=rel,quadrature_with_published_anchor=np.hypot(.407,rel)))
    return rec,slope

def seal():
    t,c=wall(),cpu()
    if (OUT/'b_seal.json').exists():
        raise RuntimeError('Already sealed')
    conf,model=prepare_model()
    rows=[]
    for case,i,arm in jobs():
        v,r=read(case,i,arm)
        assert np.isfinite(v['x']).all() and len(v['x'])==216 and r['nfev']<=45
        assert r['in_budget']
        assert v['prediction'].shape==(20,4,4) and v['S'].shape==(12,12)
        if r['prefix_fallback']:
            _,extra=read(case,i,arm,True)
            assert not extra['prefix_fallback']
        rows.append(dict(parent_observation_id=conf['observation_ids'][i],
                         **{k:t for k,t in r.items() if k!='trace'}))
    # This is the first comparison between the two interventions, after all solves have closed.
    a,b=map(packet,ARMS)
    for key in a:
        if key!='gamma_characterized':
            np.testing.assert_array_equal(a[key],b[key])
    forecast_rows=[]
    sweep=[]
    for i in range(6):
        row,curve=forecast(model,i)
        forecast_rows.append(row)
        sweep.extend(curve)
    by_cap=[]
    for cap in sorted({r['phase_cap_deg'] for r in sweep}):
        values=[r for r in sweep if r['phase_cap_deg']==cap]
        assert len(values)==6
        rho=np.median([r['switch_rms_rel'] for r in values])
        by_cap.append(dict(phase_cap_deg=cap,amp_cap=.005,materials=6,
            switch_wave_sigma_median=np.median([r['switch_wave_sigma'] for r in values]),
            instrument_wave_sigma_median=np.median([r['instrument_wave_sigma'] for r in values]),
            switch_movement_rel_median=rho,quadrature=np.hypot(.407,rho)))
    write_csv(OUT/'b_forecast_curve.csv',by_cap)
    write_csv(OUT/'b_fit_manifest.csv',rows)
    write_csv(OUT/'b_predict.csv',forecast_rows)
    write_csv(OUT/'b_forecast_sweep.csv',sweep)
    bridge._write_json(OUT/'b_seal.json',dict(fits=len(rows),forecast=len(forecast_rows),phase_predictions=len(sweep),
                  checks='physical endpoint arrays, budget, matching packets, local Jacobians and covariance',
                  seal_wall_s=wall()-t,seal_cpu_s=cpu()-c,closed_local=time.strftime('%Y-%m-%d %H:%M:%S')))
    print('B predictions sealed',len(rows),len(forecast_rows))

if __name__=='__main__':
    seal()
