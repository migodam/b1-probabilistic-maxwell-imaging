"""Independent replay of V8 section 5.2, including counterfactual mode deletions.

Under the historical exp(-i omega t) convention, solve the loaded Z equations
directly, form ROI field products, and whiten by dense Cholesky. No parent
operator is imported. The optional extract.py restores the compact inputs.
"""
import os
for flag in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[flag] = '1'
import csv
from itertools import chain
import json
from pathlib import Path
import platform
import resource
import sys
import time
import numpy as np
from scipy.linalg import cholesky, solve_triangular, svdvals
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
IN = HERE/'inputs'
OUT = HERE/'results'
A = np.array([1,4,7,8])
B = np.setdiff1d(np.arange(12), A)
P, Q = np.triu_indices(4)
NAMES = ('weak','near','dual','closed_modal')
ANCHORS = ('empty','development')
SIGMA = 1e-4 * np.sqrt(0.1/(2*0.1798))
SPERT = 0.1 * np.sqrt(216)
MODES = ('101','110','011')


def read(path):
    with (IN/path).open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with (OUT/path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=dict.fromkeys(chain.from_iterable(rows)), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def rms(x):
    return float(np.sqrt(np.mean(abs(x)**2)))


def rel(x,y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def db(x):
    return float(20*np.log10(rms(x)))


def rank(s):
    return int(np.count_nonzero(s >= 1))


def realstack(w):
    flat = w[:,P,Q].reshape(-1, *w.shape[3:])
    return np.r_[flat.real,flat.imag]


def termination(codes, ron, loss, factors=None):
    """Independent implementation of the three PIN states, loss is one-way."""
    w = 2*np.pi*3e9
    r,l,c = np.ones((3,8,3)) if factors is None else factors
    z = -1j*w*0.6e-9*l
    z[:,0] += ron*r[:,0]
    z[:,1] += ron*r[:,1] + 50j/c[:,1]
    z[:,2] += (1/(1e5*r[:,2]) - 1j*w*0.15e-12*c[:,2])**(-1)
    return ((z-50)/(z+50))[np.arange(8),codes] * 10**(-loss/10)


def loads(z, gamma):
    """Direct normalized impedance solve. Returns unit-drive waves and half-currents."""
    m = np.broadcast_to(z+np.eye(12), (*gamma.shape[:-1],12,12)).copy()
    m[...,B,B] += 2*gamma/(1-gamma)
    i = np.linalg.solve(m, np.eye(12)[:,A])
    return np.eye(4)-2*i[...,A,:], i


def first(z, gamma):
    s = np.eye(12) - 2*np.linalg.inv(z+np.eye(12))
    cross = s[np.ix_(A,B)]
    return (cross[None] * gamma[:,None]) @ cross.T


def tolerance(z, codes, ron=2., loss=1.):
    columns = []
    for idx in np.ndindex(3,8,3):
        f = np.ones((3,8,3))
        f[idx] = 1.005
        plus = loads(z,termination(codes, ron, loss, f))[0]
        f[idx] = .995
        minus = loads(z,termination(codes, ron, loss, f))[0]
        columns.append(realstack(plus-minus)/(2*np.sqrt(3)))
    return np.stack(columns,axis=-1)


def one_mode(a, label, cfg):
    """Exact single-polarization PEC component on cube and cosine-taper aperture bases."""
    k = np.pi*np.array(list(map(int,label))) / np.asarray(cfg['lengths'])
    u = np.flatnonzero(k==0).item()
    origin = a['grid'].mean(axis=0) - np.array(cfg['lengths'])/2
    def profile(points):
        ph = (points-origin)*k
        fac = np.sin(ph)
        fac[:,u] = np.cos(ph[:,u])
        return np.prod(fac,axis=1) * np.sqrt(np.prod(np.where(k==0,1,2)/np.asarray(cfg['lengths'])))
    h = np.cbrt(a['voxel'])
    field = np.zeros_like(a['grid'])
    field[:,u] = profile(a['grid']) * np.prod(np.sinc(k*h/(2*np.pi)))
    field = field.ravel()
    positions = np.repeat(cfg['sites'][:6],2,axis=0)
    t = k*cfg['aperture_side']/(2*np.pi)
    taper = np.prod(np.sinc(t)+.5*np.sinc(t-1)+.5*np.sinc(t+1))
    port = (profile(positions) * taper * (np.ravel(cfg['polarizations'][:6])==u)
            * np.sqrt(cfg['transformer_power']))
    coeff = 2j*np.pi / (k@k - (2*np.pi)**2 * (cfg['epsilon_real'] + 1j*cfg['conductivity']))
    return coeff, field, port


def field_solve(a, cfg, dev, drop):
    support = np.repeat(a['dev']!=0, 3)
    b, g, vol = a['b'].copy(), a['g_support'].copy(), a['voxel']
    z = a['z_empty_fine'].copy()  # empty calibration is frozen
    for label in drop:
        c, u, v = one_mode(a, label, cfg)
        z += c*np.outer(v,v)
        b -= c*np.outer(u,v)
        g -= c*vol*np.outer(u,u[support])
    if not dev:
        return z, b
    pol = np.repeat(a['dev']*a['beta'],3)[support]
    state = np.linalg.solve(np.eye(len(pol))-g[support]*pol,b[support])
    current = pol[:,None]*state
    e = b + g @ current
    np.testing.assert_allclose(e[support],state,rtol=1e-11,atol=1e-11)
    return z-vol*b[support].T@current, e


def jacobian(loaded, factor):
    # Shape [voxels, polarization, code, active terminal].
    field = loaded.reshape(216,3,-1,4)
    return realstack(factor*np.einsum('mcki,mckj->kijm',field,field,optimize=True))


def whiten(w, sigma):
    l = cholesky(w@w.T + sigma**2*np.eye(len(w)), lower=True)
    return lambda matrix: solve_triangular(l, SPERT*matrix, lower=True)


def analysis(a, cfg, anchor, codes, drop, floor, output, trunc, ops):
    dev = anchor == 'development'
    label = '+'.join(drop) if drop else 'none'
    name = a['name']
    key = f'{name}_{anchor}_drop{label}'
    z,e = field_solve(a, cfg, dev, drop)
    gamma = termination(codes, 2, 1)
    wave, inc = loads(z,gamma)
    returned = first(z,gamma)
    w = tolerance(z,codes)
    clean = whiten(w,SIGMA)
    full = whiten(w,np.hypot(SIGMA,floor))
    field = e @ inc.transpose(1,0,2).reshape(12,-1)
    factor = -2*a['voxel']*a['beta']
    j = jacobian(field,factor)
    m = full(j)
    if not drop and dev and name in ("near","closed_modal"):
        ops[name] = m
    sval = dict(thermal=svdvals(j)*SPERT/SIGMA, tol=svdvals(clean(j)), effective=svdvals(m))
    st = sval['effective']
    ratio = st/np.linalg.norm(st)
    f1 = svdvals(field)
    row = dict(fixture=name, anchor=anchor, drop=label,
               first_db=db(returned), modulation_db=db(wave-wave.mean(0)),
               floor=float(floor),passive_min_R=float(np.linalg.eigvalsh((z+z.conj().T)/2)[0]),
               **{k:rank(s) for k,s in sval.items()}, frobenius=np.linalg.norm(st),
               top_fraction=ratio[0]**2, participation=1/np.sum(ratio**4),
               s53=st[52],s54=st[53],s60=st[59],s86=st[85],s87=st[86],
               field_top_fraction=(f1[0]/np.linalg.norm(f1))**2,
               field_99=int(np.searchsorted(np.cumsum((f1/np.linalg.norm(f1))**2),0.99)+1))
    for kind,s in sval.items():
        output[key+'_'+kind] = s
    if not drop:
        # End-to-end independent finite difference includes all 216 material coordinates.
        zoff = a['z_empty_fine'] - a['z_empty_coarse']
        ref_z = (a['z_dev_coarse'] if dev else a['z_empty_coarse']) + zoff
        row['z_replay_relative'] = rel(z,ref_z)
        fdp,fdm = [loads(a[anchor+'_fd'+str(sign)]+zoff,gamma)[0] for sign in (1,-1)]
        fd = realstack((fdp-fdm)/(2*a['eps']))
        row['fd_direction_relative'] = rel(fd,j@a['direction'])
        row['spectra_relative_max'] = max(rel(s,a[anchor+'_'+kind]) for kind,s in sval.items())
        row['historical_fd_relative'] = rel(a[anchor+'_maxwell_fd'],st)
        row['historical_fd_rank'] = rank(a[anchor+'_maxwell_fd'])
        row['historical_64_rank'] = rank(a[anchor+'_forecast_64'])
        row['numerical_rank'] = int(np.count_nonzero(sval['thermal']>sval['thermal'][0]*1e-10))
        assert row['fd_direction_relative'] < 1e-6 and row['spectra_relative_max'] < 1e-10
        u,s,vh = np.linalg.svd(field,full_matrices=False)
        for r in (1,3,6,9,12):
            f = (u[:,:r]*s[:r])@vh[:r]
            mr = full(jacobian(f,factor))
            spec = svdvals(mr)
            assert rank(spec)<=r*(r+1)
            trunc.append(dict(fixture=name,anchor=anchor,kept=r,energy=float(np.sum(s[:r]**2)/np.sum(s**2)),
                              rank=rank(spec),upper=min(156,r*(r+1)),jacobian_relative=rel(mr,m)))
        assert rel(mr,m)<1e-10
    return row


def archived_scan_rank(a,codes):
    """New diagnostic only. Apply the archived timing/noise rules to the 30-code scan."""
    gamma = termination(codes, 3.5, .5)
    z = a['z_empty_fine']
    ref = loads(a['z_dev_fine'],gamma)[0]
    cal = loads(a['z_dev_coarse']+z-a['z_empty_coarse'],gamma)[0]
    floor = rms(ref-cal)/np.sqrt(2)
    dwell = (12.-1.032-.008*len(codes)-.001*4*len(codes))/(4*len(codes))
    sigma = 1e-4 * np.sqrt(.1/(2*dwell))
    w = tolerance(z,codes,3.5,.5)
    wave,inc = loads(z,gamma)
    field = a['b'] @ inc.transpose(1,0,2).reshape(12,-1)
    j = jacobian(field, -2*a['voxel']*a['beta'])
    return dict(fixture=a['name'], first_db=db(first(z,gamma)), dwell=dwell,
                sigma_th=sigma,floor=floor,thermal=rank(svdvals(j)*SPERT/sigma),
                tol=rank(svdvals(whiten(w,sigma)(j))),
                effective=rank(svdvals(whiten(w,np.hypot(sigma,floor))(j))))


def port_poles(a,cfg,gamma):
    result = []
    z = a['z_empty_fine']
    s = np.eye(12)-2*np.linalg.inv(z+np.eye(12))
    y = first(z,gamma)
    for label in MODES:
        c,u,v = one_mode(a,label,cfg)
        p = np.array(list(map(int,label))) / cfg['lengths']
        frequency = 1.5*np.sqrt(p@p-cfg['conductivity']**2)
        z0,_ = field_solve(a,cfg,False,[label])
        t0 = np.linalg.inv(z0+np.eye(12))
        s0 = np.eye(12)-2*t0
        h = t0@v
        denom = 1-c*(v@h)
        delta = -2*c*np.outer(h,h)/denom
        np.testing.assert_allclose(s-s0,delta,atol=2e-13,rtol=1e-11)
        omit = first(z0,gamma)
        result.append(dict(mode=label,bare_ghz=frequency,abs_coeff=abs(c),
            cross_Z_norm=np.linalg.norm((z-z0)[np.ix_(A,B)]),denom=abs(denom),
            cross_S_norm=np.linalg.norm(delta[np.ix_(A,B)]),
            wave_change_rel=rel(omit,y),first_db_change=db(omit)-db(y),
            identity_max_abs=float(np.max(abs(s-s0-delta)))))
    write('pole_residues.csv',result)


def detectable_subspaces(ops):
    near,closed = ops['near'],ops['closed_modal']
    _,sn,vn = np.linalg.svd(near,full_matrices=False)
    _,sc,vc = np.linalg.svd(closed,full_matrices=False)
    rows,cosines=[],{}
    for t in (.5,1.,2.):
        n = vn[sn>=t].T
        c = vc[sc>=t].T
        cv = svdvals(n.T@c).clip(0.,1.)
        angles = np.rad2deg(np.arccos(cv))
        cosines[f'cosine_{t:g}'] = cv
        rows.append(dict(threshold=t,open_rank=n.shape[1],closed_rank=c.shape[1],
              overlap_trace=float(cv@cv),median_angle_deg=np.median(angles),max_angle_deg=max(angles),
              rank_open_on_closed=(svdvals(near@c)>=t).sum(),rank_closed_on_open=(svdvals(closed@n)>=t).sum()))
    write('principal_angles.csv',rows)
    np.savez_compressed(OUT/'angle_cosines.npz',**cosines)


def v61():
    packet = dict(np.load(IN/'fields.npz',allow_pickle=False))
    np.testing.assert_array_equal(A,packet['active'])
    configs = json.loads((IN/'configs.json').read_text())
    gamma30 = termination(packet['codes'], 3.5,.5)
    codes = packet['codes'][:15]
    gamma = termination(codes,2,1)
    archive = {(r['fixture'],r['anchor']):r for r in read('link_rows.csv')}
    rows, output, trunc, scan_rows, ops = [],{},[],[],{}
    for name in NAMES:
        a = {k[len(name)+1:]:v for k,v in packet.items() if k.startswith(name+'_')}
        a.update(name=name, eps=packet['eps'],direction=packet['direction'])
        scan = db(first(packet[f'scan_{name}_z'], gamma30))
        check = archived_scan_rank(a,packet['codes'])
        np.testing.assert_allclose(scan,check['first_db'],atol=1e-10)
        scan_rows.append(check)
        if name=='closed_modal':
            port_poles(a,configs[name]['geometry'],gamma)
        ref = loads(a['z_dev_fine'],gamma)[0]
        cal = loads(a['z_dev_coarse']+a['z_empty_fine']-a['z_empty_coarse'],gamma)[0]
        floor = rms(ref-cal)/np.sqrt(2)
        dropped = [()] + ([(m,) for m in MODES]+[MODES] if name=='closed_modal' else [])
        for anchor in ANCHORS:
            for drop in dropped:
                row = analysis(a,configs[name]['geometry'],anchor,codes,drop,floor,output,trunc,ops)
                if not drop:
                    row['first30_empty_db'] = scan
                    old = archive[name,anchor]
                    np.testing.assert_allclose([row['first_db'],floor,SIGMA], [float(old[key]) for key in
                        ('first_path_db','material_model_component_sigma','thermal_sigma')],rtol=1e-10)
                rows.append(row)
    for anchor in ANCHORS:
        controls = [r for r in rows if r['anchor']==anchor and r['drop']=='none' and r['fixture'] in ('near','closed_modal')]
        target = min(r['frobenius'] for r in controls)
        for r in controls:
            s = output[f"{r['fixture']}_{anchor}_dropnone_effective"]
            r['equal_pair_rank'] = rank(s*target/np.linalg.norm(s))
    detectable_subspaces(ops)
    write('link_and_deletions.csv', rows)
    write('field_products.csv',trunc)
    write('extension_scan30.csv',scan_rows)
    np.savez_compressed(OUT/'material_spectra.npz',**output)
    return rows


def upper(a):
    return a[...,P,Q]


def center(a):
    return a-a.mean(axis=-3,keepdims=True)


def v7():
    data = dict(np.load(IN/'holdouts.npz',allow_pickle=False))
    controls, scores = [],[]
    for snr in (70,80):
        def spectrum(k):
            return data[k+f'__switch_{snr}']
        norms = [np.linalg.norm(spectrum(k)) for k in data['design_ids']]
        for r in read('v7_controls.csv'):
            k = r['id']
            s = spectrum(k)
            thr = rank(data[k+f'__thermal_{snr}'])
            assert rank(s)==int(r[f'switch_{snr}_rank']) and thr==int(r[f'thermal_{snr}_rank'])
            sc = s/np.linalg.norm(s)
            controls.append(dict(design=k,snr=snr,background_q=r['q_equivalent_at_3ghz'],
                   first_db=db(float(r['first_return_rms'])), thermal=thr, switch=rank(s),
                   shape_rank=rank(sc*min(norms)),shape_target=min(norms),top_fraction=sc[0]**2,
                   participation=1/np.sum(sc**4),phi=np.log1p(s**2).sum()))
    write('v7_spectra.csv',controls)
    old = {r['observation_id']:r for r in read('v7_endpoints.csv')}
    gap = 0.
    for i,k in enumerate(data['design_ids']):
        for j,snr in enumerate(data['snr_db']):
            for a,obj in enumerate(data['objects']):
                observation=f'{obj}/{k}/p4_k20_s{snr}_r2_l1_phase_p0'
                x = data['x'][i,j,a]
                truth = data['truth'][a]
                mask,take = truth>=.35,x>=.35
                r = dict(rel_l2=rel(x,truth),inside_rel_l2=rel(x[mask],truth[mask]),
                         bg_rms=rms(x[~mask]),bg_rms_error=rms((x-truth)[~mask]),
                         iou=(mask&take).sum()/(mask|take).sum(),volume_ratio=take.sum()/mask.sum())
                for arm,fn in [('h1',np.asarray),('h2',upper)]:
                    pr = data[arm+'_prediction'][i,j,a]
                    clean,raw = [data[arm+'_'+suffix][i,a] for suffix in ('clean','raw')]
                    delta = clean - data[arm+'_empty'][i]
                    for mode,measured in [('clean',clean),('noisy',raw)]:
                        err = rms(fn(pr-measured))
                        r[f'{arm}_{mode}_rms_over_sigma'] = err/2e-4
                        r[f'{arm}_{mode}_norm'] = err/rms(fn(delta))
                        if arm=='h2':
                            label = 'h2_modulated_rel_l2' if mode=='clean' else 'h2_noisy_modulated_rel_l2'
                            r[label] = rms(fn(center(pr-measured)))/rms(fn(center(delta)))
                gap = max(gap,max(abs(v-float(old[observation][key])) for key,v in r.items()))
                scores.append(dict(observation_id=observation,design=k,snr=snr,**r))
    assert len(scores)==48 and gap < 5e-11
    write('v7_scores.csv',scores)
    medians = []
    for i,k in enumerate(data['design_ids']):
        for snr in data['snr_db']:
            group = [r for r in scores if r['design']==k and r['snr']==snr]
            medians.append(dict(design=k,snr=snr,**{key:np.median([r[key] for r in group]) for key in
                                   group[0] if key not in ('observation_id','design','snr')}))
    write('v7_medians.csv',medians)
    return gap


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        start = time.perf_counter(),time.process_time()
        rows = v61()
        gap = v7()
        print('Analyzed',len(rows),'legacy conditions. V7 max score mismatch',gap)
        out = dict(host=platform.platform(),numpy=np.__version__,blas_threads=1,
             wall_s=time.perf_counter()-start[0],cpu_s=time.process_time()-start[1],
             peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024),
             v7_max_abs_score_gap=gap,v61_max_relative_spectral_error=max(r.get('spectra_relative_max',0) for r in rows),
             v61_max_relative_directional_error=max(r.get('fd_direction_relative',0) for r in rows))
        print(out)
        (OUT/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
