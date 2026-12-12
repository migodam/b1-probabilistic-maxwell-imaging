"""Replay a sealed loop independently of score.py and the parent metric helpers.

--physics additionally recomputes the material-to-impedance maps and solves for all
port waves at once. This uses neither the active-port Schur reduction nor the
matched-current reconstruction used by score.py.
"""
from common import (HERE, ROOT, CACHE, PARENT, ANCHOR, GEOS, COND, LIMIT, MAX_N,
                    make_model, read_npz, read_json, threadpool_limits, json, np, Path)
from design import HOLDOUT_SIGMA, H2_FREQUENCY
from argparse import ArgumentParser
from collections import defaultdict
from itertools import permutations
import csv


def records(folder, file):
    with (folder/file).open(newline='') as src:
        return list(csv.DictReader(src))


def complete_wave(z, active=None, gamma=None):
    """Full system b = S(a_ext + D b). D is zero on driven ports."""
    eye = np.eye(len(z))
    S = np.linalg.solve(eye+z, z-eye)
    if active is None: return S
    D = np.zeros((len(gamma),len(z)),complex)
    D[:,np.setdiff1d(np.arange(len(z)),active)] = gamma
    rhs = np.broadcast_to(S[:,active], (len(gamma),len(z),len(active)))
    return np.linalg.solve(eye-S*D[:,None,:], rhs)[:,active]


class Checks:
    def __init__(self):
        self.count = defaultdict(int)
        self.worst = defaultdict(float)
    def compare(self, label, a, b, tol=1.e-9):
        a,b = np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(label,a.shape,b.shape)
        d = float(np.max(np.abs(a-b))/max(1.,np.max(np.abs(b))))
        assert d<=tol,(label,d)
        self.worst[label] = max(self.worst[label],d)
        self.count[label] += 1
    def table(self,r,key,value):
        self.compare('csv_'+key,float(r[key]),value)


def material(check, row, x, ref, V, k, rank, saved=None):
    d = x-ref
    nt = ref@ref
    support,mask = ref>=.35,x>=.35
    check.table(row,'rel_l2', np.sqrt((d@d)/nt))
    check.table(row,'inside_rel_l2',np.linalg.norm(d[support])/np.linalg.norm(ref[support]))
    check.table(row,'bg_rms',np.sqrt(np.mean(np.square(x[~support]))))
    check.table(row,'iou',(support&mask).sum()/(support|mask).sum())
    check.table(row,'volume_ratio',mask.sum()/support.sum())
    for name,block in [('detectable',V[:,:k]),('weak',V[:,k:rank]),('null',V[:,rank:])]:
        p = block@(block.T@d)
        check.table(row,'error_'+name+'_energy',p@p)
        check.table(row,'error_'+name+'_over_truth',(p@p)/nt)
        if name=='weak': check.table(row,'error_weak_pct_total',100*(p@p)/(d@d))
        if saved is not None: check.compare('projected_'+name,saved['projected_error_'+name],p)


def waves(check,row,i,est,archive,legal,receipt):
    diff = np.triu(est['wave']-legal[COND+'_raw'][i])
    count = 20*10
    check.table(row,'train_rms',np.linalg.norm(diff)/np.sqrt(count))
    sse = (np.linalg.norm(diff)/receipt['combined_component_sigma'])**2
    check.compare('receipt_sse',receipt['data_sse'],sse)
    check.table(row,'physical_train_sigmas',np.sqrt(sse/(2*count)))
    for key in ('h1','h2'):
        take = np.triu if key=='h2' else np.asarray
        clean = take(archive[key+'_clean'][i])
        raw = take(archive[key+'_raw'][i])
        norm = np.linalg.norm(clean-take(archive[key+'_empty']))
        values = take(est[key])
        check.table(row,key+'_clean_norm',np.linalg.norm(values-clean)/norm)
        check.table(row,key+'_noisy_norm',np.linalg.norm(values-raw)/norm)
        unc = take(est[key+'_uncorrected'])
        check.table(row,key+'_clean_norm_uncorrected',np.linalg.norm(unc-clean)/norm)
        n = clean.size if key=='h1' else len(clean)*10
        check.table(row,key+'_sigmas',np.linalg.norm(values-clean)/(np.sqrt(2*n)*HOLDOUT_SIGMA))


def physical(check,models,offset,legal,archive,est,row):
    x = est['x']
    zs = [m.forward(x)[0] for m in models]
    active = legal['p4_active']
    S0 = zs[0]+offset[0]
    check.compare('S_full',est['S'],complete_wave(S0))
    for use_offset, suffix in ((True,''),(False,'_uncorrected')):
        z,z1,z2 = [u+v for u,v in zip(zs,offset,strict=True)] if use_offset else zs
        pred = complete_wave(z,active,legal[COND+'_gamma'])
        h1 = complete_wave(z1)[tuple(archive['h1_obs_indices'])]
        h2 = complete_wave(z2,archive['h2_active'],archive['h2_gamma'])
        for label,val in (('wave',pred),('h1',h1),('h2',h2)):
            check.compare('full_network_'+label+suffix,est[label+suffix],val)
    C = np.linalg.solve(np.eye(len(S0))+models[0]._feed+offset[0],models[0]._c)
    d = est['J']-est['J_ref']
    def projected(A):
        return A.conj().T@np.linalg.solve(A@A.conj().T,A@d)
    p,q = projected(C[active]),projected(C)
    check.table(row,'jrel',np.linalg.norm(d)/np.linalg.norm(est['J_ref']))
    for block,dy in (('A',p),('B',q-p),('blind',d-q)):
        check.table(row,'j_'+block+'_over_truth',(np.linalg.norm(dy)/np.linalg.norm(est['J_ref']))**2)
        check.table(row,'j_'+block+'_fraction',(np.linalg.norm(dy)/np.linalg.norm(d))**2)


def aggregates(check,folder,rows):
    bygeo = defaultdict(dict)
    for r in rows:
        bygeo[r['geometry']].setdefault(r['method'],{})[r['object']] = r
    summaries = records(folder,'summary.csv')
    assert len(summaries)==sum(map(len,bygeo.values()))
    for row in summaries:
        given = list(bygeo[row['geometry']][row['method']].values())
        assert len(given)==int(row['n'])==6
        for key,val in row.items():
            if key in ('loop','geometry','method','n') or val=='': continue
            if key in ('wall_crossed','prefix_fallback'):
                assert int(val)==sum(r[key]=='True' for r in given)
            else: check.compare('median',float(val),np.median([float(r[key]) for r in given]))
    expected = {(g,u,v) for g,t in bygeo.items() for u,v in permutations(t,2)}
    if not expected: return
    pairs = records(folder,'paired.csv')
    assert len(expected)==len(pairs)
    for row in pairs:
        g,u,v = (row[k] for k in ('geometry','test','base'))
        expected.remove((g,u,v))
        test,ref = bygeo[g][u],bygeo[g][v]
        wins = {}
        for col,val in row.items():
            if not col.endswith('_median_diff') or not val: continue
            key = col.removesuffix('_median_diff')
            delta = np.array([float(test[o][key])-float(ref[o][key]) for o in sorted(test)])
            wins[key] = delta>0 if key=='iou' else delta<0
            check.compare('median_within_pair_difference',float(val),np.median(delta))
            assert int(row[key+'_wins'])==sum(wins[key])
        both = wins['h1_clean_norm']&wins['h2_clean_norm']&wins['error_weak_over_truth']
        assert int(row['weak_h1_h2_wins'])==sum(both)
        assert int(row['l2_weak_h1_h2_wins'])==sum(both&wins['rel_l2'])


def verify(loop,physics):
    assert Path(loop).name==loop and loop not in ('','.','..')
    folder = HERE/'evidence'/loop
    cache = CACHE/loop
    check = Checks()
    rows = records(folder,'by_object.csv')
    seal = read_json(cache/'seal.json')
    def uid(row):
        return row['geometry'],row['object'],row['method']
    entries = {uid(r):r for r in seal['rows']}
    assert len(entries)==len(seal['rows'])==len(rows)==len(set(map(uid,rows)))
    trace = defaultdict(list)
    for u in records(folder,'trace.csv'): trace[uid(u)].append(u)
    assert set(trace)==set(entries)==set(map(uid,rows))
    ranks,counts,mismatch = {},defaultdict(int),[]
    cap = 450 if loop=='L5' else MAX_N
    deadlines = []
    earlier = {}
    for g in GEOS:
        if not any(r['geometry']==g for r in rows): continue
        legal = read_npz(PARENT/g/'legal.npz')
        vault = read_npz(PARENT/g/'sealed.npz')
        contract = read_json(PARENT/g/'contract.json')
        sigma = contract['conditions'][COND]['thermal_sigma']
        if physics:
            models = [make_model(g,f,holdout=h,geometry_config=contract['geometry_config'])
                      for f,h in [(1.,False),(1.,True),(H2_FREQUENCY,False)]]
            empty = [legal['z_empty_fine'],vault['z_h1_empty'],vault['z_h2_empty']]
            offset = [e-m.forward(np.zeros(m.shape))[0] for e,m in zip(empty,models,strict=True)]
        ranks[g] = []
        for i,obj in enumerate(legal['objects']):
            ref = vault['truth'][i].ravel()
            with np.load(ANCHOR/f'{g}__{obj}__truth__switch.npz',allow_pickle=False) as z:
                V = z['right_singular_vectors']
                k,r,n = z['dimension_cutoffs']
                k0 = int(np.count_nonzero(z['singular_values_raw']*.10*np.sqrt(n)>=sigma))
                assert k==k0 and r==156 and n==216
                np.testing.assert_array_equal(z['raw_material_truth'],ref)
                np.testing.assert_array_equal(z['gamma_used'],vault[COND+'_gamma'][i])
            check.compare('basis_orthogonality',V.T@V,np.eye(n))
            ranks[g].append(k0)
            for row in rows:
                if row['geometry']!=g or row['object']!=obj: continue
                counts['fits']+=1
                src = ROOT/row['source']
                manifest = entries[uid(row)]
                assert src==cache/'fits'/manifest['path']
                fit = read_npz(src)
                est = read_npz(cache/'scored'/src.name)
                meta = json.loads(fit['receipt'].item())
                assert all(manifest[k]==v for k,v in meta.items())
                assert row['observation_id']==meta['observation_id']==f'{obj}/{g}/{COND}'
                assert meta['material_evaluation_limit']==cap and meta['wall_limit']==LIMIT
                assert meta['in_budget'] and len(meta['elapsed'])==meta['nfev']<=cap
                assert np.all(np.diff(meta['elapsed'])>=0)
                assert float(row['wall_s'])==meta['wall_s'] and float(row['cpu_s'])==meta['cpu_s']
                x = est['x']
                np.testing.assert_array_equal(x,fit['x'].ravel())
                np.testing.assert_array_equal(ref,est['truth'])
                assert 0<=x.min() and x.max()<=4 and np.isfinite(x).all()
                check.compare('fitted_waves',est['wave'],fit['prediction'])
                check.compare('fitted_S',est['S'],fit['S'])
                material(check,row,x,ref,V,k,r,est)
                waves(check,row,i,est,vault,legal,meta)
                if physics: physical(check,models,offset,legal,vault,est,row)
                ts = trace[uid(row)]
                xs = fit['x_trace'].reshape(-1,216)
                ix = fit.get('trace_indices',np.arange(len(xs)))
                assert len(xs)==len(ts)==len(ix)
                np.testing.assert_allclose(xs[0],.12,rtol=0,atol=1.e-13)
                selected = []
                for j,(t,z,a) in enumerate(zip(ts,xs,ix,strict=True)):
                    assert int(t['step'])==a and int(t['trace_index'])==j
                    assert float(t['elapsed'])==meta['elapsed'][a]
                    assert float(t['objective'])==meta['objective'][a]
                    assert t['accepted']==str(meta['accepted'][a])
                    assert (t['in_budget']=='True')==(meta['elapsed'][a]<=LIMIT)
                    assert float(t['data_sse'])==meta['data_history'][a]
                    check.table(t,'physical_train_sigmas',np.sqrt(meta['data_history'][a]/400))
                    material(check,t,z,ref,V,k,r)
                    counts['stored_material_steps']+=1
                    if t['in_budget']=='False': counts['overrun_trials']+=1
                    if t['selected']=='True':
                        assert t['in_budget']=='True'
                        np.testing.assert_array_equal(x,z)
                        selected.append(int(a))
                assert selected==[int(row['selected_step'])]
                paid = np.where(np.asarray(meta['elapsed'])<=LIMIT)[0]
                cost = np.asarray(meta['objective'])
                if cost[selected[0]]>np.min(cost[paid])*(1.+1.e-10):
                    mismatch.append([row['observation_id'],row['method']])
                if meta['wall_s']>LIMIT:
                    counts['wall_crossed']+=1
                if loop=='L5':
                    j0 = int(paid[np.argmin(cost[paid])])
                    assert selected[0]==j0 and float(row['selected_s'])==meta['elapsed'][j0]<=LIMIT
                    check.compare('selected_data_sse',meta['data_sse'],meta['data_history'][j0])
                    assert meta['prefix_fallback']==(row['prefix_fallback']=='True')
                    assert (meta['wall_s']>LIMIT)==(row['wall_crossed']=='True')
                    if row['method'] in ('dbim','trf-root'):
                        assert meta['prefix_fallback']==(meta['solver_seconds']>LIMIT)
                    if meta['prefix_fallback']:
                        assert row['method'] in ('dbim','trf-root')
                        assert meta['prefix_time']==meta['elapsed'][j0]
                        assert not meta['success']
                        outer_upper = meta['prefix_time']+max(0.,meta['wall_s']-meta['solver_seconds'])
                        counts['prefixes']+=1
                        deadlines.append(dict(observation=row['observation_id'],method=row['method'],
                                  evaluated=meta['nfev'],paid=len(paid),chosen_eval=j0+1,
                                  chosen_s=meta['prefix_time'],wall_s=meta['wall_s'],
                                  chosen_outer_upper_s=outer_upper,
                                  last_eval_s=meta['elapsed'][-1]))
                    # Optional historical comparison, never used to select an L5 point.
                    prev = CACHE/'L4'/'fits'/src.name
                    if prev.is_file() and (CACHE/'L4'/'seal.json').is_file():
                        with np.load(prev,allow_pickle=False) as old:
                            prev_meta = json.loads(old['receipt'].item())
                            prev_cost = np.asarray(prev_meta['objective'])
                            prev_paid = np.where(np.asarray(prev_meta['elapsed'])<=LIMIT)[0]
                            prev_j = prev_paid[np.argmin(prev_cost[prev_paid])]
                            loc = np.where(ix==prev_j)[0]
                            audit = earlier.setdefault(row['method'],dict(shared_fits=0,
                                identical_prefix_objectives=0,identical_previous_best_x=0,
                                identical_final_x=0))
                            audit['shared_fits']+=1
                            audit['identical_prefix_objectives']+=int(np.array_equal(cost[:len(prev_cost)],prev_cost))
                            audit['identical_previous_best_x']+=int(len(loc)>0 and np.array_equal(xs[loc[0]],old['x']))
                            audit['identical_final_x']+=int(np.array_equal(x,old['x']))
            print(loop,g,obj,'verified',flush=True)
    aggregates(check,folder,rows)
    result = dict(loop=loop,full_network_replay=physics,**counts,truth_anchor_ranks=ranks,
                  checks=sum(check.count.values()),
                  worst_scaled_abs_delta=max(check.worst.values()),maxima=check.worst,
                  nonminimum_paid_objective=mismatch)
    if loop=='L5':
        result.update(evaluation_limit=cap,wall_limit=LIMIT,prefix_checks=deadlines,
                      post_deadline_evaluations=sum(t['evaluated']-t['paid'] for t in deadlines),
                      comparison_against_l4=earlier)
    out = folder/('physics_replay.json' if physics else 'saved_replay.json')
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(out,counts,result['worst_scaled_abs_delta'],mismatch,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--loop',nargs='+',required=True)
    p.add_argument('--physics',action='store_true')
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for loop in args.loop: verify(loop,args.physics)
