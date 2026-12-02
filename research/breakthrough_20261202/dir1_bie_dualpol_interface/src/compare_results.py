"""Form specimen-level paired intervals and preserve failures and incomplete lanes."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import median

from scipy.stats import binom, binomtest

from prepare_observations import TASK, write
from score_study import PIXELS


METRICS = ('material','double')
KEYS = ('material','inside','background','background_rms','double','double_tm','double_te',
        'double_at_prior_grid','double_at_prior_grid_tm','double_at_prior_grid_te',
        'source_tm','source_te','receiver_tm','receiver_te','train_tm','train_te',
        'success','wall_budget_s','selected_wall_s','wall_actual_s','cpu_actual_s','error')


def interval(values):
    ordered=sorted(values)
    n=len(ordered)
    if not n:
        return None
    k=max([0]+[i for i in range(1,n//2+1) if 2*binom.cdf(i-1,n,.5)<=.05])
    wins=sum(x>1e-12 for x in ordered)
    losses=sum(x< -1e-12 for x in ordered)
    tests=binomtest(wins,wins+losses,.5) if wins+losses else None
    win_interval=tests.proportion_ci(.95) if tests else None
    return dict(n=n,median=float(median(ordered)),low=ordered[k-1] if k else None,
                high=ordered[n-k] if k else None,
                rank=[k,n-k+1] if k else None,
                nominal_confidence=.95,actual_coverage=float(1-2*binom.cdf(k-1,n,.5)) if k else None,
                wins=wins,ties=n-wins-losses,losses=losses,
                exact_sign_p=tests.pvalue if tests else None,
                exact_win_interval=[win_interval.low,win_interval.high] if win_interval else None,
                ordered=ordered)


def all_data(root):
    entries={}
    for file in (root/'scored').glob('*/*/metrics.json'):
        row=json.loads(file.read_text())
        entries[(row['id'],row['method'],row['mode'])]=row
    return entries


def value(data,alias,method,mode,key):
    return data.get((alias,method,mode),{}).get(key)


def difference(data,alias,key,mode,reference):
    target=value(data,alias,'bie',mode,key)
    if reference=='pixel_envelope':
        candidates={method:value(data,alias,method,mode,key) for method in PIXELS}
        if any(v is None for v in candidates.values()):
            return None
        arm=min(candidates,key=candidates.get)
        base=candidates[arm]
    else:
        arm=reference
        base=value(data,alias,'bie' if reference=='bie_tm' else reference,
                   'tm' if reference=='bie_tm' else mode,key)
    if target is None or base is None:
        return None
    return dict(baseline=base,bie=target,difference=base-target,
                relative=(base-target)/base if base else None,method=arm)


def fresh(data,cohort):
    tested=['pixel_envelope',*PIXELS,'bie_tm']
    conclusions={}
    material_rows=[]
    for specimen in cohort:
        alias=specimen['id']
        conditions=[row['id'] for row in specimen['observations']]
        record=dict(id=alias,family=specimen['geometry']['family'],conditions=conditions)
        record['shape']=[]
        for condition in conditions:
            shape=value(data,condition,'bie','dual','success')
            baselines=[value(data,condition,m,'dual','success') for m in PIXELS]
            record['shape'].append(dict(alias=condition,bie=shape,
                                        baseline=any(baselines) if None not in baselines else None,
                                        bie_tm=value(data,condition,'bie','tm','success')))
        record['comparisons']={}
        for reference in tested:
            by_metric={}
            for key in METRICS:
                rows=[difference(data,condition,key,'dual',reference) for condition in conditions]
                valid=[r for r in rows if r is not None]
                relative=[r['relative'] for r in valid if r['relative'] is not None]
                by_metric[key] = dict(condition_pairs=rows,complete=len(valid)==len(rows),
                                      difference=sum(r['difference'] for r in valid)/len(rows)
                                      if len(valid)==len(rows) else None,
                                      relative=sum(relative)/len(rows) if len(relative)==len(rows) else None)
            record['comparisons'][reference]=by_metric
        material_rows.append(record)
    for reference in tested:
        summary={}
        for key in METRICS:
            matches=[r['comparisons'][reference][key] for r in material_rows]
            summary[key]={'absolute':interval([r['difference'] for r in matches if r['complete']]),
                          'relative':interval([r['relative'] for r in matches if r['relative'] is not None])}
        conclusions[reference]=summary
    families={}
    for row in material_rows:
        family=families.setdefault(row['family'],dict(specimens=0, successes=0,bi_count=0,pixel_count=0,
                                                       tm_count=0,known_conditions=0,net_new=0))
        family['specimens']+=1
        records=row['shape']
        family['successes']+=int(sum(r['bie'] is True for r in records)>=3)
        family['bi_count']+=sum(r['bie'] is True for r in records)
        family['pixel_count']+=sum(r['baseline'] is True for r in records)
        family['tm_count']+=sum(r['bie_tm'] is True for r in records)
        for v in records:
            if v['bie'] is not None and v['baseline'] is not None:
                family['known_conditions']+=1
                family['net_new']+=int(v['bie'])-int(v['baseline'])
    envelopes=conclusions['pixel_envelope']
    numeric=all(r['absolute'] and r['absolute']['n']==16 and r['absolute']['low'] is not None
                and r['absolute']['low']>0 and r['relative'] and r['relative']['median']>=.10
                for r in envelopes.values())
    shape_gate=all(r['specimens']==4 and r['successes']>=3 for r in families.values()) and len(families)==4
    shape_gate=shape_gate and sum(r['net_new'] for r in families.values())>0
    condition_summaries={}
    for suffix in ('f05','f10','h05','h10'):
        cases=[f"{row['id']}_{suffix}" for row in material_rows]
        features={}
        for key in METRICS:
            rows=[difference(data,alias,key,'dual','pixel_envelope') for alias in cases]
            good=[row for row in rows if row is not None]
            features[key]=dict(paired_difference=interval([r['difference'] for r in good]),
                               bie_median=median([r['bie'] for r in good]) if good else None,
                               pixel_median=median([r['baseline'] for r in good]) if good else None)
        shape_rows=[next(item for item in row['shape'] if item['alias'].endswith(f'_{suffix}'))
                    for row in material_rows]
        features['morphology']=dict(dual_bie=sum(row['bie'] is True for row in shape_rows),
                                   tm_bie=sum(row['bie_tm'] is True for row in shape_rows),
                                   best_pixel=sum(row['baseline'] is True for row in shape_rows))
        condition_summaries[suffix]=features
    return dict(specimen_pairs=material_rows,summaries=conclusions,shape_by_family=families,
                condition_summaries=condition_summaries,
                both_numeric_pass=numeric,shape_pass=shape_gate,qualifies=numeric and shape_gate)


def historic(data,cohort):
    comparison=[]
    for specimen in cohort:
        alias=specimen['id']
        row=dict(id=alias,shape=specimen['shape'])
        for mode in ('tm','dual'):
            result={key:difference(data,alias,key,mode,'pixel_envelope') for key in METRICS}
            shape=value(data,alias,'bie',mode,'success')
            joint=shape is True and all(r is not None and r['relative'] is not None
                                       and r['relative']>=.10 for r in result.values())
            row[mode]=dict(metrics=result,shape=shape,joint=joint)
        comparison.append(row)
    main=[row['dual']['joint'] for row in comparison if row['shape'] in ('shell','corner_gap','sparse')]
    return dict(specimens=comparison,qualifies=len(main)==3 and all(main))


def matrix_file(path, data):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=('id','material_id','method','mode',*KEYS),
                              extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        for key in sorted(data):
            writer.writerow(data[key])


def main():
    parser=ArgumentParser()
    parser.add_argument('--run',type=Path,default=TASK/'run')
    args=parser.parse_args()
    root=args.run
    data=all_data(root)
    result={}
    for name,fn in (('historical',historic),('cohort',fresh)):
        manifest=root/'sealed'/f'{name}.json'
        if manifest.is_file():
            result[name]=fn(data,json.loads(manifest.read_text()))
    result['n_scored']=sum('error' not in r for r in data.values())
    result['n_errors']=sum('error' in r for r in data.values())
    write(root/'scored'/'comparisons.json',result)
    matrix_file(root/'scored'/'matrix.csv',data)


if __name__=='__main__':
    main()
