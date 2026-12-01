"""Replay the single-Born 45 s diagnostic gate from candidate vectors and held-out arrays."""

import json

import numpy as np
from scipy.ndimage import binary_propagation, label, map_coordinates
from scipy.stats import binom

from audit_projection_split import HERE, OLD, RUN
from audit_recovery_split import smooth_material
from materials import CAVITY, DISKS, STRIPS, contrast, polygon_mask


METHOD = 'subcell32_aniso_dbim'
CONTROLS = ('pulse32_dbim', 'pulse32_cie_i', 'pulse64_dbim',
            'rt032_dbim', 'rt032_cie_i', 'subcell32_iso_dbim')


def read(path):
    return json.loads(path.read_text())


def material(q, method):
    if method.startswith('subcell'):
        f = q[:1024].reshape(32, 32)/6.5
        nodes = q[1024:].reshape(4, 4)
        mesh = np.indices((32,32))*3/31.
        amplitude = map_coordinates(nodes, mesh, order=1, mode='nearest', prefilter=False)
        fn = smooth_material(f, amplitude)
        return lambda x, y: fn(x, y)[0]-1
    n = round(len(q)**.5)
    grid = q.reshape(n,n)

    def evaluate(x, y):
        i, j = np.floor((np.asarray(x)+1)*n/2).astype(int), np.floor((np.asarray(y)+1)*n/2).astype(int)
        inside = (i>=0)&(i<n)&(j>=0)&(j<n)
        return np.where(inside,grid[j.clip(0,n-1),i.clip(0,n-1)],0.)

    return evaluate


def morph(name, fine, chi):
    n = len(chi)
    axis = 2*(np.arange(n)+.5)/n-1
    if name == 'shell':
        mask = polygon_mask(axis[None,:], axis[:,None], CAVITY)
        cx, cy = np.floor((1+np.mean(CAVITY, axis=0))*n/2).astype(int)
        result = dict(cavity_rms=float(np.linalg.norm(chi[mask])/np.sqrt(mask.sum())),
                      cavity_air_fraction=float(np.sum(mask & (chi<=.6))/mask.sum()))
        for threshold, tag in ((.6, 'air'), (2.7, 'low')):
            air = chi <= threshold
            edge = np.zeros_like(air)
            edge[[0,-1],:] = air[[0,-1],:]
            edge[:,[0,-1]] = air[:,[0,-1]]
            exterior = binary_propagation(edge, mask=air)
            result[f'cavity_centroid_{tag}_enclosed'] = bool(air[cy,cx] and not exterior[cy,cx])
        return result
    if name == 'corner_gap':
        t = np.linspace(.12,.88,171)[:,None]
        lines = []
        for vertices in STRIPS:
            start, stop = vertices[[0,3]].mean(axis=0), vertices[[1,2]].mean(axis=0)
            lines.append(start*(1-t)+stop*t)
        m = (lines[0]+lines[1])/2
        okay = (fine(*lines[0].T)>=2.9)&(fine(*lines[1].T)>=2.9)&(fine(*m.T)<=.6)
        return dict(gap_and_strips_fraction=float(okay.mean()))
    labels, _ = label(chi>=1.75)
    counts = np.bincount(labels.ravel())
    xy = np.array([d[:2] for d in DISKS])
    x,y = np.floor((xy+1)*n/2).astype(int).T
    used = set(labels[y,x]) - {0}
    significant = set(np.flatnonzero(counts>=4)) - {0}
    return dict(sparse_centers_distinct=len(used), sparse_false_bodies=len(significant-used))


def verify(alias, info, method, ref):
    track = RUN / 'online' / alias / f'{method}__born.json'
    meta = read(track)
    with np.load(track.with_suffix('.npz')) as p, np.load(RUN/'blind'/f'{alias}.npz') as online:
        y = online['y']
        assert np.array_equal(y,p['training_y'])
        prediction = p['audit_predictions']
        misfits = np.linalg.norm((prediction-y).reshape(len(prediction),-1),axis=1)/np.linalg.norm(y)
        paid = [i for i,row in enumerate(meta['audits'])
                if row['solution_residual']<=1e-8 and row['physical_qualified'] and
                row['wall_s']<=45 and np.isfinite(misfits[i])]
        if not paid:
            return dict(missing_paid_candidate=True)
        winner = min(paid,key=lambda i:(misfits[i],i))
        assert winner == meta['choices']['wall']['45.0']
        q = p['audit_parameters'][winner].copy()
    idx = f'{method}__born__audit{winner:04d}'
    pth = RUN / 'fine_selected' / alias / f'{idx}.npz'
    saved = read(pth.with_suffix('.json'))
    name = info['shape']
    decode = material(q,method)
    axis = 2*(np.arange(1024)+.5)/1024-1
    truth = contrast(name,axis[None,:],axis[:,None])
    l2 = np.linalg.norm(decode(axis[None,:],axis[:,None])-truth)/np.linalg.norm(truth)
    with np.load(pth) as pred:
        ax = 2*(np.arange(512)+.5)/512-1
        chi = decode(ax[None,:],ax[:,None])
        img_delta = float(np.max(abs(pred['eps']-(1+chi))))
        block = np.ix_(ref['rx_out'],ref['tx_out'])
        derr = np.linalg.norm((pred['fine_y']-ref['clean'])[block])/np.linalg.norm(ref['clean'][block])
    metrics = dict(material_L2=float(l2),fine_both=float(derr),**morph(name,decode,chi))
    diffs = {key:abs(float(value)-float(saved[key])) for key,value in metrics.items()}
    # Distinct quadrature/implicit solves can change a few last digits in a sharp band.
    assert img_delta<2e-7 and max(diffs.values())<2e-9,(idx,img_delta,diffs)
    return dict(selected=winner, paid_count=len(paid), wall_s=meta['audits'][winner]['wall_s'],
                campaign_wall_s=meta['total']['wall_s'], coarse_train=float(misfits[winner]),
                independent_score_max_abs_diff=max(diffs.values()), image_max_abs_diff=img_delta,**metrics)


def decision(cases):
    effects, shapes, ten, envelopes, missing = {}, {}, {}, {}, {}
    for name, arms in cases.items():
        unpaid = [method for method, item in arms.items() if item.get('missing_paid_candidate')]
        if unpaid:
            missing[name] = unpaid
            continue
        new = arms[METHOD]
        baselines = [arms[k] for k in CONTROLS]
        gain, signed, envelope = {}, {}, {}
        for score in ('material_L2','fine_both'):
            best = min(CONTROLS, key=lambda method: arms[method][score])
            benchmark = arms[best][score]
            gain[score] = 1-new[score]/benchmark if benchmark>0 else None
            signed[score] = benchmark-new[score]
            envelope[score] = dict(method=best,value=benchmark,new=new[score],fractional_gain=gain[score])
        effects[name] = signed
        envelopes[name] = envelope
        ten[name] = all(x is not None and x>=.1 for x in gain.values())
        if name=='shell':
            shapes[name] = (new['cavity_centroid_low_enclosed'] and new['cavity_air_fraction']>=.8
                            and new['cavity_rms']<=.9*min(x['cavity_rms'] for x in baselines)
                            and not all(x['cavity_centroid_low_enclosed'] for x in baselines))
        elif name=='corner_gap':
            highest = max(x['gap_and_strips_fraction'] for x in baselines)
            shapes[name] = new['gap_and_strips_fraction']>=max(.5,highest+.1)
        else:
            best = max((x['sparse_centers_distinct'],-x['sparse_false_bodies']) for x in baselines)
            count, fp = new['sparse_centers_distinct'],new['sparse_false_bodies']
            shapes[name] = count==4 and fp==0 and (count,-fp)>best
    positive = all(delta > 0 for row in effects.values() for delta in row.values())
    signs = {}
    for metric in ('material_L2', 'fine_both'):
        witness = np.sign([row[metric] for row in effects.values()])
        wins, losses = int(np.sum(witness > 0)), int(np.sum(witness < 0))
        nonzero = wins + losses
        signs[metric] = dict(wins=wins, losses=losses, ties=len(witness)-nonzero,
                             one_sided_sign_p_if_exchangeable=float(binom.sf(wins-1, nonzero, .5))
                             if nonzero else 1.)
    complete = not missing and set(cases)=={'shell','corner_gap','sparse'}
    return dict(complete=complete,stage2=bool(complete and positive and ten['shell'] and shapes['shell']
                                             and any(ten[k] and shapes[k] for k in ('corner_gap','sparse'))),
                missing_45s=missing,baseline_envelopes=envelopes,
                baseline_min_minus_new=effects, descriptive_sign_counts=signs,
                same_material_dual_10pct=ten,morphology=shapes)


def main():
    cases, port_rechecks = {}, {}
    other_run = read(HERE/'evidence/astra_blind_ports.json')
    for alias,info in read(RUN/'private/observation_index.json').items():
        if info['pol']!='TE' or info['shape'] not in ('shell','corner_gap','sparse'):
            continue
        with np.load(OLD/'offline'/f"{info['id']}.npz") as reference:
            cases[info['shape']] = {method:verify(alias,info,method,reference)
                                    for method in (*CONTROLS,METHOD)}
            name = info['shape']
            port_rechecks[name] = {}
            for method, case in cases[name].items():
                other = other_run[name][method]
                selected = other['selected']
                if case.get('missing_paid_candidate'):
                    assert selected is None
                    continue
                assert case['selected']==selected
                track = RUN/'fine_selected'/alias/f'{method}__born__audit{selected:04d}.npz'
                with np.load(track) as official, np.load(HERE/'evidence/astra_blind_ports.npz') as independent:
                    y, z = official['fine_y'], independent[f'{name}__{method}']
                    delta = np.linalg.norm(y-z)/np.linalg.norm(y)
                    port_rechecks[name][method] = dict(all_ports_relative=float(delta),
                                                      largest_port_absolute=float(abs(y-z).max()),
                                                      residual=other['residual'])
                    assert delta<2e-7
    result = decision(cases)
    equivalent = read(RUN/'stage1b_gate.json')
    assert equivalent['stage2_authorized'] == result['stage2']
    assert equivalent['complete_match'] == result['complete']
    for name, case in equivalent['cases'].items():
        if name in result['missing_45s']:
            assert set(case['missing']) == set(result['missing_45s'][name])
            continue
        assert case['morphology_qualified'] == result['morphology'][name]
        assert case['dual_reduction_10pct'] == result['same_material_dual_10pct'][name]
        for metric, effect in case['effects'].items():
            independently = result['baseline_envelopes'][name][metric]
            assert abs(effect['baseline']-independently['value'])<2e-9
            assert abs(effect['proposed']-independently['new'])<2e-9
    (HERE/'evidence/astra_blind_reconstruction.json').write_text(
        json.dumps(dict(independent_materials=3,gate=result,cases=cases,
                        independent_flux_replay=port_rechecks),indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
