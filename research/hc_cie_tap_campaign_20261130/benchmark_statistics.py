"""Post-seal paired evidence from offline score CSVs. No forward solves or prediction reads.

Example
    python benchmark_statistics.py --scores results/stage1_scores.csv \
        --output results/paired_statistics.json --markdown results/paired_statistics.md

Read native generator contrast labels only for the original R13/R14 observations
appearing in the supplied scored table. The sealed material arrays are never opened.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import comb, isfinite
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREES = HERE.parents[1] / 'research/delegated/max_struct_r1'
HISTORICAL = HERE.parent / 'hc_cie_vl_benchmark_20261129/all_results.csv'
ORIGINAL_R = re.compile(r'^r(?:13_fresh|14_new)_\d{4}$')
MEASURED = re.compile(r'(FoamTwinDiel|FoamDielInt|FoamDielExt|twodielTM_8f|dielTM_dec8f)')
CURRENT = 'new_scored'
ARCHIVE = 'archived_20261129'


def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(row, name):
    raw = row.get(name)
    if raw in ('', None):
        return None
    value = float(raw)
    return value if isfinite(value) else None


def material(key):
    measured = MEASURED.search(key)
    if measured:
        return measured.group(1)
    if key.startswith('austria_'):
        return 'Austria'  # one geometric template; no across-condition inference
    return key.split('__')[0]


def contrast_strata(keys):
    strata = {}
    for prefix, relative in (
        ('r13_', 'r13_worktree/research/research_max_struct_r13/sealed_truth/fresh48'),
        ('r14_', 'r14_worktree/research/research_max_struct_r14/sealed_truth/independent24'),
    ):
        needed = {material(k) for k in keys if k.startswith(prefix)}
        if not needed:
            continue
        source = WORKTREES / relative / 'GENERATOR_MANIFEST.json'
        for row in json.loads(source.read_text(encoding='utf-8'))['cases']:
            key = row['case_id']
            if key not in needed:
                continue
            if prefix == 'r13_':
                strata[key] = 'low' if row['family_variant'] == 0 else 'high_containing'
            else:
                strata[key] = row['contrast_regime_name']
        if needed - strata.keys():
            raise ValueError(f'Missing native contrast design for {sorted(needed - strata.keys())}')
    return strata


def groups(row, strata):
    key = row['obs_key']
    base = material(key)
    if '__noise' in key or '__tap_noise' in key:
        return ('noise_sweep',)
    if ORIGINAL_R.fullmatch(key):
        if row.get('rx') not in ('24', '48', 24, 48):
            raise ValueError(f'Unrecognized native R13/R14 receiver count at {key}')
        regime = strata[base]
        aperture = 'half' if int(row['rx']) == 24 else 'full'
        high = 'low' if regime == 'low' else 'high_or_mixed'
        return ('native_96_original', 'R13_R14', key[:3].upper(), f'R13_R14/aperture_{aperture}',
                f'R13_R14/contrast_{high}', f'{key[:3].upper()}/native_{regime}')
    if '__paired_' in key and ORIGINAL_R.fullmatch(base):
        split=key.split('__paired_')[1]
        return ('full_half_matched_96', 'full_half_matched_96/'+split,
                'R13_R14_paired_apertures', 'R13_R14_paired_apertures/'+split)
    if key.startswith('s2d_'):
        layout = key.split('__')[1].rsplit('_', 1)[0]
        names = ['SRAP_all_layouts', 'SRAP/'+layout]
        if layout in ('pw360','pw180'):
            names.extend(('SRAP_full_half','native_96_original','full_half_matched_96',
                          'full_half_matched_96/'+('full' if layout=='pw360' else 'half')))
        return tuple(names)
    if key.startswith('austria_'):
        return ('Austria_conditions',)
    if MEASURED.search(key):
        if key.startswith('Foam'):
            return ('Fresnel_2005_original', 'Fresnel_all')
        native = 'Fresnel_2001_balanced' if '2001_' in key else 'Fresnel_2005_balanced'
        layout = key.split('__')[-1]
        return (native, native+'/'+layout, 'Fresnel_all')
    return (row.get('suite') or 'other',)


def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(pos, neg) + 1)) / (2 ** n))


def summarize(values, inference, seed, reps):
    """One signed value per independent material; positive means improvement."""
    v = np.asarray(values, dtype=float)
    wins, losses = int((v > 0).sum()), int((v < 0).sum())
    out = dict(materials=len(v), wins=wins, losses=losses, ties=len(v)-wins-losses,
               mean_improvement=float(v.mean()), median_improvement=float(np.median(v)))
    if inference and len(v) >= 2:
        rng = np.random.default_rng(seed)
        means = v[rng.integers(len(v), size=(reps, len(v)))].mean(axis=1)
        out.update(mean_improvement_bootstrap95=np.quantile(means, [.025, .975]).tolist(),
                   exact_two_sided_sign_p=sign_p(wins, losses))
    return out


def metric(row, field):
    if field == 'source':
        return number(row, 'held_source_res' if row.get('held_source_res') not in (None,'') else 'heldout_res')
    if field == 'source_reciprocal':
        return number(row, 'held_source_reciprocal_res')
    if field == 'receiver':
        return number(row, 'held_receiver_res')
    if field in ('hq','runaway'):
        l2 = number(row, 'rel_l2')
        iou = number(row, 'iou')
        if l2 is None or (field == 'hq' and iou is None):
            return None
        return float(l2 > 1.5) if field == 'runaway' else float(l2 <= .5 and iou >= .7)
    return number(row, field)


def joint_change(pairs):
    """Direction of change in lossless training fit vs material/holdout error."""
    out = Counter()
    ids = defaultdict(list)
    for key,(a,b) in pairs.items():
        target = 'source' if MEASURED.search(key) else 'rel_l2'
        x,y = metric(a,target),metric(b,target)
        r,s = number(a,'train_res'),number(b,'train_res')
        if None in (x,y,r,s):
            continue
        def direction(first,second):
            return 'lower' if first < second else 'higher' if first > second else 'tie'
        event = 'train_'+direction(r,s)+'__target_'+direction(x,y)
        out[event] += 1
        ids[event].append(key)
    return dict(counts=dict(out), observation_ids=dict(ids))


def summarize_group(pairs, name, seed, reps):
    ids = sorted(pairs)
    infer = not name.startswith('Austria')
    out = dict(observations=len(ids), materials=len({material(k) for k in ids}), metrics={},
               data_vs_material_or_heldout=joint_change(pairs))
    for field in ('rel_l2','int_l2','bg_l2','iou','hq','runaway','source','source_reciprocal','receiver','train_res'):
        by_material = defaultdict(list)
        left, right = [], []
        gains, losses = [], []
        for key in ids:
            a,b = pairs[key]
            x,y = metric(a,field),metric(b,field)
            if x is None or y is None:
                continue
            gain = x-y if field in ('iou','hq') else y-x
            by_material[material(key)].append(gain)
            left.append(x)
            right.append(y)
            if gain > 0:
                gains.append(key)
            elif gain < 0:
                losses.append(key)
        if not left:
            continue
        score = summarize([np.mean(v) for v in by_material.values()], infer, seed, reps)
        score.update(observation_pairs=len(left), candidate_observation_median=float(np.median(left)),
                     control_observation_median=float(np.median(right)))
        if field in ('hq','runaway'):
            # A positive change in runaway means a catastrophic failure was avoided.
            score.update(candidate_events=int(sum(left)), control_events=int(sum(right)),
                         improved_observations=gains,worsened_observations=losses)
            if infer and all(len(v)==1 for v in by_material.values()) and len(by_material)>=2:
                score['exact_paired_discordance_p']=sign_p(len(gains),len(losses))
        out['metrics'][field]=score
    return out


def guard_signal(row):
    flag=(row.get('guard_reason') or '').strip()
    return flag if flag.lower() not in ('','none','false','null') else None


def compare(candidate, control, strata, seed, reps, is_guard=False):
    common = sorted(candidate.keys() & control.keys())
    partition = defaultdict(dict)
    for key in common:
        a,b = candidate[key], control[key]
        for name in groups(a,strata):
            partition[name][key] = (a,b)
    output = dict(paired_observations=len(common), candidate_only=sorted(candidate.keys()-control.keys()),
                  groups={name:summarize_group(pairs,name,seed,reps) for name,pairs in partition.items()})
    if is_guard:
        splits = {}
        for name,pairs in partition.items():
            reasons=Counter(guard_signal(a) or 'not_triggered' for a,b in pairs.values())
            subsets={}
            for fired in (True,False):
                items={k:p for k,p in pairs.items() if bool(guard_signal(p[0]))==fired}
                if items:
                    subsets['triggered' if fired else 'not_triggered']=summarize_group(items,name,seed,reps)
            splits[name]=dict(reasons=dict(reasons), outcomes=subsets)
        output['guard_against_same_unguarded_schedule']=splits
    return output


def index_rows(rows):
    indexed = defaultdict(dict)
    for row in rows:
        arm,key = row['arm'],row['obs_key']
        if key in indexed[arm]:
            raise ValueError(f'Duplicate {key}/{arm} in one numerical contract')
        indexed[arm][key]=row
    return indexed


def numerical_contract(row):
    return tuple(row.get(k,'') for k in ('backend','precision','per_stage','audit_stride','gamma'))


def analyse(rows, archived, strata, seed, reps, target='avl_cie'):
    archives = index_rows(archived)
    contracts=defaultdict(list)
    for row in rows:
        contracts[numerical_contract(row)].append(row)
    result=dict(seed=seed,bootstrap_replicates=reps,interval='95% percentile interval for mean paired material improvement',
                statistical_unit='Independent material or measured object. Average signed paired observation deltas within each object before inference. Austria is descriptive.',
                exact_tests='Two-sided material sign test ignoring exact ties; paired binary discordance only if one condition per object. Exploratory, unadjusted across metrics and strata.',
                sign='Positive improvements favor candidate; absolute input medians and event totals count observations.',
                contrast='Original R13 variant 0 low, other variants high-containing; R14 native low/high/mixed. Combined high_or_mixed is not a pure-high stratum.',
                comparisons=[])
    for contract, values in sorted(contracts.items()):
        by_arm=index_rows(values)
        desired=[(arm,'soft_cie') for arm in by_arm if arm!='soft_cie']
        desired += [('avl_cie','adaptive_open'),('fixed_guard','vl_10'),('avl_cie','fixed_guard')]
        desired += [(target,'hard_cie'),(target,'avl_cie'),('avl_cie_net',target),
                    ('avl_cie_net','bp_unet'),('avl_cie_net','soft_postunet')]
        for arm,ref in dict.fromkeys(desired):
            if arm not in by_arm or ref not in by_arm:
                continue
            report=compare(by_arm[arm],by_arm[ref],strata,seed,reps,
                           (arm,ref) in [('avl_cie','adaptive_open'),('fixed_guard','vl_10')])
            report['control_only']=sorted(by_arm[ref].keys()-by_arm[arm].keys())
            result['comparisons'].append(dict(arm=arm,control=ref,evidence_origin='matched_new',
                candidate_origin=CURRENT,control_origin=CURRENT,backend_contract=list(contract),**report))
        for arm in dict.fromkeys([target,'soft_cie']):
            if arm not in by_arm:
                continue
            for ref in (('soft_cie','vl_03','vl_10','hard_cie','d2_cont') if arm==target else ('soft_cie',)):
                if ref not in archives:
                    continue
                report=compare(by_arm[arm],archives[ref],strata,seed,reps)
                if report['paired_observations']:
                    result['comparisons'].append(dict(arm=arm,control=ref,evidence_origin='cross_backend_archive',
                        candidate_origin=CURRENT,control_origin=ARCHIVE,backend_contract=list(contract),**report))
    return result


def human(report):
    lines=['# 配对材料统计','',
           '每个材料先平均其配对观测差，再计算材料级平均改善和百分位区间。正值表示候选改善。高质量与失控是每个观测的事件数。精确检验未校正多重比较。','',
           '| 数值合同 | 候选／对照 | 证据来源 | 组 | 观测／材料 | 全图或未见源胜／负／平 | 平均改善 [95%] | 符号检验 p | 高质量数 | 失控数 |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for pair in report['comparisons']:
        for name,g in pair['groups'].items():
            scores=g['metrics']
            main=scores.get('rel_l2') or scores.get('source')
            if not main:
                continue
            ci=main.get('mean_improvement_bootstrap95')
            mean=f"{main['mean_improvement']:.4g}"+(f' [{ci[0]:.3g}, {ci[1]:.3g}]' if ci else '')
            p=main.get('exact_two_sided_sign_p')
            def events(field):
                value=scores.get(field)
                return f"{value['candidate_events']}/{value['control_events']}" if value else '—'
            wins='/'.join(str(main[k]) for k in ('wins','losses','ties'))
            lines.append('| '+' | '.join(('/'.join(pair['backend_contract']),pair['arm']+'/'+pair['control'],
                pair['evidence_origin'],name,f"{g['observations']}/{g['materials']}",wins,mean,
                f'{p:.4g}' if p is not None else '—',events('hq'),events('runaway')))+' |')
    lines+=['','## 同日程保护消融','',
            '改善与恶化分别列出。误差方向比较使用原训练复场，以及合成材料全图或实物未见源误差。','',
            '| 候选／无保护对照 | 组 | 子集 | 观测／材料 | 高质量新增／丢失 | 失控避免／新增 | 训练误差降且目标误差升 |',
            '|---|---|---|---:|---:|---:|---:|']
    for pair in report['comparisons']:
        split=pair.get('guard_against_same_unguarded_schedule',{})
        for name,detail in split.items():
            if '/' in name:
                continue
            for subset,score in detail['outcomes'].items():
                def changes(metric):
                    value=score['metrics'].get(metric)
                    if not value:
                        return '—'
                    return f"{len(value['improved_observations'])}/{len(value['worsened_observations'])}"
                count=score['data_vs_material_or_heldout']['counts'].get('train_lower__target_higher',0)
                lines.append('| '+' | '.join((pair['arm']+'/'+pair['control'],name,subset,
                    f"{score['observations']}/{score['materials']}",changes('hq'),changes('runaway'),str(count)))+' |')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores',nargs='+',type=Path,required=True,help='Offline scored fresh CSV(s) after their respective cohort seals')
    parser.add_argument('--archive',type=Path,default=HISTORICAL)
    parser.add_argument('--supplement-plan',type=Path,help='Expand observations sharing one paid prediction')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--markdown',type=Path)
    parser.add_argument('--target',default='avl_cie')
    parser.add_argument('--seed',type=int,default=20261130)
    parser.add_argument('--bootstrap',type=int,default=4000)
    args=parser.parse_args()
    if args.bootstrap<1:
        parser.error('--bootstrap must be positive')
    rows=[r for path in args.scores for r in read_table(path)]
    if not rows or any(not row.get('backend') or
                       all(number(row,field) is None for field in ('rel_l2','held_source_res')) for row in rows):
        parser.error('--scores requires fresh rows with backend and offline material or held-source scores')
    if args.supplement_plan:
        by_key=defaultdict(list)
        for row in rows:
            by_key[row['obs_key']].append(row)
        aliases=json.loads(args.supplement_plan.read_text(encoding='utf-8'))['aliases']
        rows.extend(dict(row,obs_key=key,reused_observation=parent)
                    for key,parent in aliases.items() for row in by_key[parent])
    archived=read_table(args.archive)
    strata=contrast_strata([row['obs_key'] for row in rows])
    result=analyse(rows,archived,strata,args.seed,args.bootstrap,args.target)
    result['input_paths']={'fresh':[str(p) for p in args.scores],'archive':str(args.archive)}
    if args.supplement_plan:
        result['input_paths']['supplement_plan']=str(args.supplement_plan)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    text=human(result)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True,exist_ok=True)
        args.markdown.write_text(text,encoding='utf-8')
    else:
        print(text,end='')


if __name__=='__main__':
    main()
