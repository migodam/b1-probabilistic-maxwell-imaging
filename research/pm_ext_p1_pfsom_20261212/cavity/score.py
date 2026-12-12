"""Post-seal scoring, including two distinct Hilbert-space error decompositions."""
from common import *
from current import loaded_derivative
from concurrent.futures import ProcessPoolExecutor
from jacobian_nullspace import decomposition, csv_dump
from score_window import Holdouts, material_metrics, holdout_metrics, HOLDOUT_SIGMA
from acquire import rms

TABLE = HERE/'evidence'
SCORED = METHODS+('archive',)
KEYS = ('rel_l2','inside_rel_l2','bg_rms','iou','volume_ratio','h1_clean_norm','h2_clean_norm',
        'h1_noisy_norm','h2_noisy_norm','h1_sigmas','h2_sigmas','train_rms','wall_s','cpu_s',
        'nfev','error_weak_energy','error_weak_over_truth','error_weak_pct_total',
        'error_detectable_over_truth','error_null_over_truth','background_weak_over_truth',
        'jrel','j_A_over_truth','j_B_over_truth','j_blind_over_truth',
        'j_A_fraction','j_B_fraction','j_blind_fraction','prediction_s','selected_step','lock_initial',
        'pressure_wall_cpu_ratio')


def detect_current(S,C,Q,A,gamma,geo,oid,anchor):
    """Independent B after profiling all A directions, at a common singular cutoff."""
    rows = []
    arrays = {}
    for name,gg in (('matched',gamma[:1]*0),('first3',gamma[:3]),('all20',gamma)):
        L = loaded_derivative(C@Q,load_transfer(S,A,gg))
        a,b = np.split(L,[len(A)*len(C)],axis=1)
        ua,sa,_ = linalg.svd(a,full_matrices=False,check_finite=False)
        _,s,vh = linalg.svd(L,full_matrices=False,check_finite=False)
        cut = 1.e-10*s[0]
        ua = ua[:,sa>cut]
        Bcond = b-ua@(ua.conj().T@b)
        sb = linalg.svdvals(Bcond,check_finite=False)
        strong = s>=RTOL*s[0]
        rows.append(dict(geometry=geo,object=oid,anchor=anchor,codes=name,
                         complex_rows=L.shape[0],complex_joint_rank=int((s>cut).sum()),
                         complex_A_rank=int((sa>cut).sum()),complex_cond_B_rank=int((sb>cut).sum()),
                         locked=int(strong.sum()),A_kept_global=int((sa>=RTOL*s[0]).sum()),
                         B_cond_kept_global=int((sb>=RTOL*s[0]).sum()),
                         B_weight_in_lock=normsq(vh[strong,a.shape[1]:])/strong.sum(),
                         top=float(s[0]),relative_B_gain=float(sb[0]/s[0])))
        assert rows[-1]['complex_joint_rank']==rows[-1]['complex_A_rank']+rows[-1]['complex_cond_B_rank']
        arrays.update({f'{name}_L':L,f'{name}_s':s,f'{name}_sA':sa,f'{name}_sB':sb})
    save(CACHE/'spectra'/f'{geo}__{oid}__{anchor}.npz',**arrays)
    return rows


def split_j(Q,Jref,J):
    e = J-Jref
    coeff = Q.conj().T@e
    elems = dict(A=normsq(coeff[:4]),B=normsq(coeff[4:]),blind=normsq(e-Q@coeff))
    total = normsq(e)
    out = dict(jrel=np.sqrt(total/normsq(Jref)),j_closure=abs(sum(elems.values())/total-1.))
    for name,n in elems.items():
        out['j_'+name+'_over_truth'] = n/normsq(Jref)
        out['j_'+name+'_fraction'] = n/total
    return out


def get_basis(geo,oid,level,truth):
    p = ANCHOR/f'{geo}__{oid}__{level}__switch.npz'
    with np.load(p,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['raw_material_truth'],truth)
        r0,r1,n = [int(v) for v in z['dimension_cutoffs']]
        assert n==216 and r1==156
        return (z['right_singular_vectors'].T,r0,r1,z['raw_material_estimate'])


def projections(coordinates,truth,x):
    vh,eff,r,_ = coordinates
    return decomposition(vh,eff,r,truth,x)


def common_steps(geo,idx,oid,ref,basis,hold,vol,dict_for_holdout):
    subset = {}
    for method in ('som','tsom','pf-a','pf'):
        z = read_npz(endpoint(geo,idx,method))
        r = json.loads(z['receipt'].item())
        subset[method] = (z['x_trace'],r)
    steps = min(int(np.count_nonzero(np.asarray(r['elapsed'])<=LIMIT)) for _,r in subset.values())
    assert steps>0
    result = []
    for method,(xs,r) in subset.items():
        i = int(np.argmin(r['objective'][:steps]))
        x = np.ascontiguousarray(xs[i],dtype=np.float64)
        errors,_ = projections(basis,ref,x)
        h1,h2 = hold.waves(x.tobytes())
        result.append(dict(geometry=geo,object=oid,method=method,n_prefix=steps,selected_step=i,
                           paid_s=r['elapsed'][steps-1],selected_s=r['elapsed'][i],
                           error_weak_over_truth=errors['error_weak_over_truth'],
                           error_weak_energy=errors['error_weak_energy'],
                           error_weak_pct_total=errors['error_weak_pct_total'],
                           **material_metrics(x,ref,vol),**holdout_metrics('h1',h1,dict_for_holdout,idx),
                           **holdout_metrics('h2',h2,dict_for_holdout,idx,triangle=True)))
        save(endpoint(geo,idx,method,'equal_steps'),x=x,h1=h1,h2=h2,n_prefix=steps,selected_step=i)
    return result


def geometry(geo):
    study = study_for(geo)
    a = study.arrays
    sealed = read_npz(PARENT/geo/'sealed.npz')
    hold = Holdouts(study.contract,sealed)
    A = a['p4_active']
    S0,B,C,G,Q = effective_waves(study.model,A)
    # Probe the same materials on the coarse plane without the fixed empty offset.
    def remove_offset(S,offset):
        I = np.eye(len(S))
        return z_to_s(2*np.linalg.inv(I-S)-I-offset)[0]
    def raw_readouts(x):
        h1_raw = z_to_s(hold.h1_model.forward(x)[0])[0][hold.h1_idx]
        h2_raw = load(z_to_s(hold.h2_model.forward(x)[0])[0],hold.active,hold.gamma)[0]
        return h1_raw,h2_raw
    vol = np.prod(np.diff(a['axes'],axis=1)[:,0])
    rows,ranks,equal = [],[],[]
    x0 = np.full(216,.12)
    init = S0+C@solve_current(B,G,x0)
    ranks += detect_current(init,C,Q,A,a[COND+'_gamma'],geo,'common','initial_nominal')
    for idx,oid in enumerate(a['objects']):
        y = a[COND+'_raw'][idx]
        ref = sealed['truth'][idx].ravel()
        jt = solve_current(B,G,ref)
        Strue = S0+C@jt
        ranks += detect_current(Strue,C,Q,A,sealed[COND+'_gamma'][idx],geo,str(oid),'truth_session')
        truth_basis = get_basis(geo,oid,'truth',ref)
        blank_basis = get_basis(geo,oid,'background',ref)
        equal += common_steps(geo,idx,oid,ref,truth_basis,hold,vol,sealed)
        for method in SCORED:
            arc = method=='archive'
            path = (PARENT/geo/'fits'/f'{COND}__native__{idx:02d}.npz' if arc else endpoint(geo,idx,method))
            z = read_npz(path)
            meta = json.loads(z['receipt'].item())
            x = np.ascontiguousarray(z['x'].ravel(),dtype=np.float64)
            if arc:
                np.testing.assert_array_equal(x,truth_basis[3])
            J = solve_current(B,G,x)
            S = S0+C@J
            pred = load(S,A,a[COND+'_gamma'])[0]
            err = np.linalg.norm(pred-z['prediction'])/np.linalg.norm(z['prediction'])
            assert err<1.e-10, (path,err)
            mat,fields = projections(truth_basis,ref,x)
            bg,_ = projections(blank_basis,ref,x)
            # Always evaluate both readouts; do not share @lru_cache timings across arms.
            t = perf_counter()
            h1,h2 = Holdouts.waves.__wrapped__(hold,x.tobytes())
            pay = perf_counter()-t
            original_S = remove_offset(S,study.model.offset)
            wave_uncorrected = load(original_S,A,a[COND+'_gamma'])[0]
            h1_uc,h2_uc = raw_readouts(x)
            metrics = material_metrics(x,ref,vol)
            metrics['train_rms_uncorrected'] = rms(upper(wave_uncorrected-y))
            for lab,value in [('h1',h1_uc),('h2',h2_uc)]:
                baseline = holdout_metrics(lab,value,sealed,idx,triangle=lab=='h2')
                metrics[lab+'_clean_norm_uncorrected'] = baseline[lab+'_clean_norm']
            for lab,value in [('h1',h1),('h2',h2)]:
                metrics.update(holdout_metrics(lab,value,sealed,idx,triangle=lab=='h2'))
                metrics[lab+'_sigmas'] = metrics[lab+'_clean_rms']/(np.sqrt(2)*HOLDOUT_SIGMA)
            row = dict(geometry=geo,object=str(oid),observation_id=f'{oid}/{geo}/{COND}',
                       method=method,archive_reference=arc,source=str(path.relative_to(ROOT)),
                       exact_wave_check=err,thermal_effective_rank=truth_basis[1],
                       weak_dimension=156-truth_basis[1],null_dimension=60,
                       train_rms=rms(upper(pred-y)),prediction_s=pay,acquisition_s=12.,
                       physical_train_sigmas=rms(upper(pred-y))/(np.sqrt(2)*meta['combined_component_sigma']),
                       wall_s=meta.get('wall_s',meta['solver_seconds']),cpu_s=meta.get('cpu_s'),
                       solver_s=meta['solver_seconds'],nfev=meta['nfev'],stop=meta['stop'],
                       stage1_s=meta.get('stage1_seconds'),stage1_nfev=meta.get('stage1_nfev'),
                       stage1_stop=meta.get('stage1_stop'),warm_s=meta.get('warm_seconds'),
                       shared_setup_s=meta['shared_setup_seconds'],prefix_fallback=meta['prefix_fallback'],
                       wall_crossed=meta['solver_seconds']>LIMIT,background_weak_over_truth=bg['error_weak_over_truth'],
                       background_weak_pct=bg['error_weak_pct_total'],
                       **metrics,**mat,**split_j(Q,jt,J))
            if not arc:
                row['pressure_wall_cpu_ratio'] = row['wall_s']/row['cpu_s']
            if 'ranks' in z:
                key = 'warm_step' if method=='pf-dbim' else 'selected_step'
                row.update({key:int(z['selected_step'])},lock_initial=int(z['ranks'][0]),
                           lock_final=int(z['ranks'][-1]),max_lock_leak=float(z['max_lock_leak']),
                           state_tau2=float(z['tau2']))
                if method!='pf-dbim':
                    imax = int(np.count_nonzero(np.array(meta['elapsed'])<=LIMIT))-1
                    last = z['x_trace'][imax]
                    before = material_metrics(last,ref,vol)
                    row.update({f'last_{k}':v for k,v in before.items()})
                    row['last_weak_over_truth'] = projections(truth_basis,ref,last)[0]['error_weak_over_truth']
                    row['accepted_prefix_steps'] = imax+1
                    si = row['selected_step']
                    if si>0:
                        row['aux_train_sigmas'] = np.sqrt(z['aux_data_sse'][si-1]/(2*upper(y).size))
                        row['aux_state_sigmas'] = np.sqrt(z['state_sse'][si-1]/(2*z['currents_last'].size*z['tau2']))
                    if imax==len(z['x_trace'])-1:
                        row['last_state_rel'] = np.sqrt(z['state_sse'][-1]/normsq(z['currents_last']))
                    row['aux_final_data_sse'] = z['aux_data_sse'][imax-1] if imax else None
                    row['physical_last_data_sse'] = normsq(upper(load(
                        S0+C@solve_current(B,G,last),A,a[COND+'_gamma'])[0]-y))/meta['combined_component_sigma']**2
                    np.testing.assert_array_equal(x,z['x_trace'][row['selected_step']])
            save(endpoint(geo,idx,method,'scored'),x=x,truth=ref,J=J,J_ref=jt,S=S,
                 wave=pred,h1=h1,h2=h2,wave_uncorrected=wave_uncorrected,
                 h1_uncorrected=h1_uc,h2_uncorrected=h2_uc,**fields)
            rows.append(row)
        print(geo,oid,'scored',flush=True)
    return rows,ranks,equal


def aggregate(rows):
    summaries,paired = [],[]
    for geo in GEOS:
        base = [r for r in rows if r['geometry']==geo]
        by_arm = {method:[r for r in base if r['method']==method] for method in SCORED}
        for method,data in by_arm.items():
            assert len(data)==6
            row = dict(geometry=geo,method=method,n=6,wall_crossed=sum(v['wall_crossed'] for v in data),
                       prefix_fallback=sum(v['prefix_fallback'] for v in data))
            for k in KEYS:
                values = [r[k] for r in data if r.get(k) is not None]
                if values:
                    row[k] = float(np.median(values))
            summaries.append(row)
        for name in ('pf','pf-dbim'):
            for ref,reference in by_arm.items():
                if name==ref: continue
                r = dict(geometry=geo,test=name,base=ref)
                for k in ('rel_l2','inside_rel_l2','bg_rms','iou','h1_clean_norm','h2_clean_norm',
                          'error_weak_energy','error_weak_over_truth','error_weak_pct_total','jrel'):
                    delta = np.array([x[k]-z[k] for x,z in zip(by_arm[name],reference,strict=True)])
                    r[k+'_median_diff'] = float(np.median(delta))
                    r[k+'_wins'] = int(np.sum(delta>0 if k=='iou' else delta<0))
                paired.append(r)
    csv_dump(TABLE/'summary.csv',summaries)
    csv_dump(TABLE/'paired.csv',paired)
    return summaries


def score_worker(name):
    with threadpool_limits(limits=1):
        return geometry(name)


def main():
    seal = read_json(CACHE/'seal.json')
    keys = {(r['geometry'],r['object'],r['method']) for r in seal['rows']}
    assert len(keys)==len(METHODS)*2*6
    for g in GEOS:
        for idx in range(6):
            for method in METHODS:
                assert (g,f'pmpc09_3d_{idx+1:02}',method) in keys and endpoint(g,idx,method).is_file()
    rows,ranks,equal = [],[],[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for rs,ks,es in pool.map(score_worker,GEOS):
            equal += es
            rows += rs
            ranks += ks
    csv_dump(TABLE/'equal_steps.csv',equal)
    csv_dump(TABLE/'by_object.csv',rows)
    csv_dump(TABLE/'current_ranks.csv',ranks)
    summaries = aggregate(rows)
    archive = next(r for r in summaries if r['geometry']=='closed_modal' and r['method']=='archive')
    np.testing.assert_allclose(archive['error_weak_pct_total'],82.31270779640202,atol=1.e-10,rtol=0.)
    audit = dict(independent=6,paired_geometries=2,refits=len(keys),
                 archived_references=12,archive_weak_pct=archive['error_weak_pct_total'],
                 max_j_closure=max(r['j_closure'] for r in rows),
                 max_x_closure=max(r['error_projection_closure'] for r in rows),
                 max_raw_replay=max(r['exact_wave_check'] for r in rows),
                 max_lock_leak=max(r.get('max_lock_leak',0) for r in rows),
                 crossed=sum(r['wall_crossed'] for r in rows),prefixes=sum(r['prefix_fallback'] for r in rows))
    assert max(audit[k] for k in audit if k.startswith('max_'))<1.e-8
    (TABLE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    main()
