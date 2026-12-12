"""Post-seal scoring for P1-v2. Run after each loop, never from the online fitter."""
from common import (HERE, ROOT, CACHE, PARENT, ANCHOR, GEOS, COND, LIMIT, np, json, Path,
                    study_for, effective_waves, solve_current, vscale, load, upper, normsq,
                    read_npz, read_json, save, threadpool_limits, perf_counter, z_to_s)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from jacobian_nullspace import decomposition, csv_dump
from score_window import Holdouts, material_metrics, holdout_metrics, HOLDOUT_SIGMA
from acquire import rms

MEASURES = ('rel_l2','inside_rel_l2','bg_rms','iou','volume_ratio','h1_clean_norm','h2_clean_norm',
            'h1_noisy_norm','h2_noisy_norm','h1_sigmas','h2_sigmas','train_rms','physical_train_sigmas',
            'wall_s','cpu_s','nfev','prediction_s','selected_s','pressure_wall_cpu_ratio',
            'error_detectable_energy','error_weak_energy','error_null_energy','error_weak_over_truth',
            'error_weak_pct_total','error_detectable_over_truth','error_null_over_truth',
            'background_weak_over_truth','state_defect_rel','jrel','j_A_over_truth','j_B_over_truth',
            'j_blind_over_truth','j_A_fraction','j_B_fraction','j_blind_fraction')
PAIR_KEYS = ('rel_l2','inside_rel_l2','bg_rms','iou','h1_clean_norm','h2_clean_norm','h1_noisy_norm',
             'h2_noisy_norm','error_weak_energy','error_weak_over_truth','error_weak_pct_total',
             'error_detectable_over_truth','error_null_over_truth','jrel','wall_s','cpu_s')


def basis_for(geo,oid,anchor,truth):
    path = ANCHOR/f'{geo}__{oid}__{anchor}__switch.npz'
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['raw_material_truth'],truth)
        n,r,total = map(int,z['dimension_cutoffs'])
        assert total==216 and r==156
        return z['right_singular_vectors'].T,n,r


def current_errors(Q,Jref,J):
    delta = J-Jref
    coeff = Q.conj().T@delta
    pieces = dict(A=normsq(coeff[:4]),B=normsq(coeff[4:]),blind=normsq(delta-Q@coeff))
    total = normsq(delta)
    out = dict(jrel=np.sqrt(total/normsq(Jref)),j_closure=abs(sum(pieces.values())-total)/max(total,1.e-30))
    for key,value in pieces.items():
        out[f'j_{key}_over_truth'] = value/normsq(Jref)
        out[f'j_{key}_fraction'] = value/total if total>0 else None
    return out


def checked_manifest(loop):
    root = CACHE/loop
    seal = read_json(root/'seal.json')
    groups = {}
    for row in seal['rows']:
        g,m,oid = row['geometry'],row['method'],row['object']
        assert g in GEOS and oid in (f'pmpc09_3d_{i:02}' for i in range(1,7))
        idx = int(oid[-2:])-1
        assert row.get('in_budget',True)
        name = Path(row.get('path',f'{g}__{idx:02}__{m}.npz')).name
        p = root/'fits'/name
        with np.load(p,allow_pickle=False) as z:
            r = json.loads(z['receipt'].item())
            assert all(row[key]==r[key] for key in ('geometry','object','method'))
            assert r.get('observation_id',f'{oid}/{g}/{COND}')==f'{oid}/{g}/{COND}'
            assert r.get('in_budget',True)
            assert z['x'].size==216 and np.isfinite(z['x']).all()
            assert z['prediction'].shape==(20,4,4) and np.isfinite(z['prediction']).all()
        group = groups.setdefault(g,{})
        assert (idx,m) not in group
        group[idx,m] = name
    assert groups
    for g,group in groups.items():
        assert set(i for i,_ in group)==set(range(6)),g
        assert all({m for i,m in group if i==k}=={m for _,m in group} for k in range(6)),g
    return groups


def path_metrics(z,meta,identity,basis,truth,vol):
    """Project saved materials only. An absent trajectory remains explicitly absent."""
    x = z['x'].ravel()
    present = 'x_trace' in z and np.asarray(z['x_trace']).size>0
    xs = z['x_trace'].reshape(-1,216) if present else x[None,:]
    steps = np.asarray(z.get('trace_indices',np.arange(len(xs))),int) if present else np.array([-1])
    limit = float(meta.get('wall_limit',LIMIT))
    rows = []
    V,k,r = basis
    norm = truth@truth
    def lookup(name,i,j):
        if 'trace_'+name in z:
            vals = z['trace_'+name]
            return vals[j].item() if j<len(vals) else None
        vals = meta.get(name,[])
        return vals[i] if isinstance(vals,list) and 0<=i<len(vals) else None
    for j,(i,xx) in enumerate(zip(steps,xs,strict=True)):
        if not np.isfinite(xx).all(): continue
        clock = lookup('elapsed',i,j)
        if not present: clock = meta.get('prefix_time') or meta.get('selected_s')
        sse = lookup('data_history',i,j) if present else meta.get('data_sse')
        train = np.sqrt(sse/(2*upper(z['prediction']).size)) if sse is not None else None
        coef = V@(xx-truth)
        a,b,c = [normsq(w) for w in (coef[:k],coef[k:r],coef[r:])]
        ok = bool(clock<=limit) if clock is not None else (True if not present else None)
        rows.append(dict(**identity,step=int(i),trace_index=j,elapsed=clock,objective=lookup('objective',i,j),
                         data_sse=sse,physical_train_sigmas=train,
                         accepted=lookup('accepted',i,j),in_budget=ok,endpoint_only=not present,
                         selected=False,endpoint_match=bool(np.array_equal(xx,x)),
                         error_detectable_energy=a,error_weak_energy=b,error_null_energy=c,
                         error_detectable_over_truth=a/norm,error_weak_over_truth=b/norm,
                         error_null_over_truth=c/norm,error_weak_pct_total=100*b/max(a+b+c,1e-30),
                         **material_metrics(xx,truth,vol)))
    match = [q for q in rows if q['endpoint_match'] and q['in_budget'] is not False]
    if match:
        chosen = z.get('selected_step',meta.get('selected_step'))
        picked = next((q for q in match if chosen is not None and q['step']==int(chosen)),match[-1])
        picked['selected'] = True
    else:
        picked = {}
    return rows,dict(selected_step=picked.get('step'),selected_s=picked.get('elapsed'),
                     trace_rows=len(rows) if present else 0,
                     trace_paid=sum(q['in_budget'] is True for q in rows) if present else 0,
                     trace_matched=bool(match) if present else None)


def solve_holdouts(hold,x):
    """Original coarse pulse operators, both with and without fixed empty impedance calibration."""
    t = perf_counter()
    z1 = hold.h1_model.forward(x)[0]
    z2 = hold.h2_model.forward(x)[0]
    h1 = z_to_s(z1+hold.h1_offset)[0][hold.h1_idx]
    h2 = load(z_to_s(z2+hold.h2_offset)[0],hold.active,hold.gamma)[0]
    seconds = perf_counter()-t
    u1 = z_to_s(z1)[0][hold.h1_idx]
    u2 = load(z_to_s(z2)[0],hold.active,hold.gamma)[0]
    return h1,h2,u1,u2,seconds


def one_geometry(spec):
    loop,g,group = spec
    with threadpool_limits(limits=1):
        base = CACHE/loop
        study = study_for(g)
        data = study.arrays
        sealed = read_npz(PARENT/g/'sealed.npz')
        hold = Holdouts(study.contract,sealed)
        A,gamma = data['p4_active'],data[COND+'_gamma']
        S0,B,C,G,Q = effective_waves(study.model,A)
        vol = float(np.prod(np.diff(data['axes'],axis=1)[:,0]))
        setting = study.contract['conditions'][COND]
        sigma = np.hypot(setting['thermal_sigma'],setting['model_sigma'])
        rows,traces = [],[]
        for idx,oid in enumerate(data['objects']):
            y = data[COND+'_raw'][idx]
            truth = sealed['truth'][idx].ravel()
            jt = solve_current(B,G,truth)
            basis = basis_for(g,oid,'truth',truth)
            bg = basis_for(g,oid,'background',truth)
            for (i,m),name in group.items():
                if i!=idx: continue
                source = base/'fits'/name
                z = read_npz(source)
                meta = json.loads(z['receipt'].item())
                ident = dict(loop=loop,geometry=g,object=str(oid),observation_id=f'{oid}/{g}/{COND}',method=m)
                x = np.ascontiguousarray(z['x'].ravel(),dtype=np.float64)
                J = solve_current(B,G,x)
                S = S0+C@J
                pred = load(S,A,gamma)[0]
                physical_err = np.linalg.norm(pred-z['prediction'])/max(np.linalg.norm(z['prediction']),1.e-30)
                assert physical_err<1.e-8,(source,physical_err)
                defect = np.linalg.norm(J-vscale(x)*(B+G@J))/max(np.linalg.norm(J),1.e-30)
                assert defect<1.e-8,(source,defect)
                mat,fields = decomposition(*basis,truth,x)
                b_errors,_ = decomposition(*bg,truth,x)
                h1,h2,u1,u2,pay = solve_holdouts(hold,x)
                eye = np.eye(len(S))
                Zu = 2*np.linalg.inv(eye-S)-eye-study.model.offset
                wave_uc = load(z_to_s(Zu)[0],A,gamma)[0]
                metrics = material_metrics(x,truth,vol)
                for lab,value,uc in [('h1',h1,u1),('h2',h2,u2)]:
                    metrics.update(holdout_metrics(lab,value,sealed,idx,triangle=lab=='h2'))
                    metrics[lab+'_sigmas'] = metrics[lab+'_clean_rms']/(np.sqrt(2)*HOLDOUT_SIGMA)
                    raw = holdout_metrics(lab,uc,sealed,idx,triangle=lab=='h2')
                    metrics[lab+'_clean_norm_uncorrected'] = raw[lab+'_clean_norm']
                path,selected = path_metrics(z,meta,ident,basis,truth,vol)
                traces.extend(path)
                limit = float(meta.get('wall_limit',LIMIT))
                wall = meta.get('wall_s',meta.get('solver_seconds'))
                cpu = meta.get('cpu_s')
                row = dict(**ident,source=str(source.relative_to(ROOT)),exact_wave_check=float(physical_err),
                           thermal_effective_rank=basis[1],weak_dimension=156-basis[1],null_dimension=60,
                           physical_train_sigmas=rms(upper(pred-y))/(np.sqrt(2)*sigma),state_defect_rel=defect,
                           train_rms=rms(upper(pred-y)),train_rms_uncorrected=rms(upper(wave_uc-y)),
                           prediction_s=pay,acquisition_s=setting['time_s'],wall_s=wall,cpu_s=cpu,
                           solver_s=meta.get('solver_seconds'),nfev=meta.get('nfev'),stop=meta.get('stop'),
                           wall_limit=limit,wall_crossed=bool(wall is not None and wall>limit),
                           prefix_fallback=bool(meta.get('prefix_fallback',False)),
                           pressure_wall_cpu_ratio=wall/cpu if wall and cpu else None,
                           shared_setup_s=meta.get('shared_setup_seconds'),
                           background_weak_over_truth=b_errors['error_weak_over_truth'],
                           background_weak_pct=b_errors['error_weak_pct_total'],
                           **selected,**metrics,**mat,**current_errors(Q,jt,J))
                for key,value in meta.items():
                    if key not in row and isinstance(value,(str,float,int,bool)):
                        row[key] = value
                save(base/'scored'/name,x=x,truth=truth,J=J,J_ref=jt,S=S,wave=pred,h1=h1,h2=h2,
                     wave_uncorrected=wave_uc,h1_uncorrected=u1,h2_uncorrected=u2,**fields)
                rows.append(row)
            print(g,oid,'scored',flush=True)
        return rows,traces


def aggregate(rows,dest):
    summaries,paired = [],[]
    for geo in dict.fromkeys(r['geometry'] for r in rows):
        cases = [r for r in rows if r['geometry']==geo]
        arms = {m:sorted((r for r in cases if r['method']==m),key=lambda v:v['object'])
                for m in dict.fromkeys(r['method'] for r in cases)}
        for m,data in arms.items():
            assert len(data)==6 and len(set(v['object'] for v in data))==6
            row = dict(loop=data[0]['loop'],geometry=geo,method=m,n=len(data),
                       wall_crossed=sum(v['wall_crossed'] for v in data),
                       prefix_fallback=sum(v['prefix_fallback'] for v in data))
            for k in MEASURES:
                v = [r[k] for r in data if r.get(k) is not None]
                if len(v)==len(data): row[k]=float(np.median(v))
            summaries.append(row)
            print(geo,m,'L2/weak/H1/H2',*[f'{row[k]:.6f}' for k in (
                'rel_l2','error_weak_over_truth','h1_clean_norm','h2_clean_norm')],flush=True)
        for m,ref in permutations(arms,2):
            p = dict(loop=cases[0]['loop'],geometry=geo,test=m,base=ref,n=6)
            wins = {}
            for key in PAIR_KEYS:
                if any(v.get(key) is None for v in arms[m]+arms[ref]): continue
                d = np.array([r[key]-b[key] for r,b in zip(arms[m],arms[ref],strict=True)])
                wins[key] = (d>0) if key=='iou' else (d<0)
                p[key+'_wins'] = int(sum(wins[key]))
                p[key+'_median_diff'] = float(np.median(d))
            joint = wins['error_weak_over_truth'] & wins['h1_clean_norm'] & wins['h2_clean_norm']
            p['weak_h1_h2_wins'] = int(sum(joint))
            p['l2_weak_h1_h2_wins'] = int(sum(joint & wins['rel_l2']))
            paired.append(p)
    csv_dump(dest/'summary.csv',summaries)
    if paired: csv_dump(dest/'paired.csv',paired)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--loop',required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    args = p.parse_args()
    assert Path(args.loop).name==args.loop and args.loop not in ('','.','..')
    groups = checked_manifest(args.loop)
    dest = HERE/'evidence'/args.loop
    specs = [(args.loop,g,group) for g,group in groups.items()]
    if args.workers==1 or len(specs)==1:
        results = [one_geometry(s) for s in specs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(one_geometry,specs))
    rows = [v for rs,_ in results for v in rs]
    traces = [v for _,ts in results for v in ts]
    csv_dump(dest/'by_object.csv',rows)
    csv_dump(dest/'trace.csv',traces)
    aggregate(rows,dest)
    audit = dict(loop=args.loop,independent=6,geometries=list(groups),refits=len(rows),trace_rows=len(traces),
                 max_j_closure=max(r['j_closure'] for r in rows),
                 max_x_closure=max(r['error_projection_closure'] for r in rows),
                 max_raw_replay=max(r['exact_wave_check'] for r in rows),
                 max_state_defect=max(r['state_defect_rel'] for r in rows),
                 crossed=sum(r['wall_crossed'] for r in rows),prefixes=sum(r['prefix_fallback'] for r in rows),
                 unmatched_traces=sum(r['trace_matched'] is False for r in rows))
    assert max(audit[k] for k in audit if k.startswith('max_'))<1.e-8
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__':
    main()
