"""Aggregate the frozen tests by material condition, keeping previously exposed cases separate."""
from pathlib import Path
import numpy as np
import csv, json, shutil

HERE=Path(__file__).resolve().parent
SYN=HERE.parents[2]/'.artifacts'/HERE.parent.name/'synthetic'
ALL=tuple(f'{k}_e{i:02d}' for k in ('shell','hollow','gap') for i in (6,9,12))
DEV=('shell_e09','hollow_e09')
NEW=tuple(c for c in ALL if c not in DEV)
M=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Soft-Wave','Port-Wave','Shape-LM','Shape-Soft','Shape-Port')
LABEL=dict(shell='偏心核壳',hollow='空心立方体',gap='近间隙双球')
K=('rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative')
MEAS=K+('fine_rel_l2','target_interior_rel_l2','target_support_rel_l2','background_rms','volume_ratio',
        'h1_relative','h2_relative','h1_sigma','h2_sigma','train_delta','train_sigma','wall_seconds',
        'elapsed_coarse','prediction_seconds','wall_at_choice','late_count')
BETTER=((1,0),(2,0),(3,0),(4,3),(4,0),(5,0),(6,5),(7,6),(7,5),(7,0),(7,1),(7,2),(7,4))
def case(c):
    k,eps=c.split('_e')
    return LABEL[k]+' '+str(int(eps))+(' †' if c in DEV else '')
def read(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,data):
    with path.open('w',encoding='utf-8',newline='') as f:
        keys=list(dict.fromkeys(k for row in data for k in row))
        wr=csv.DictWriter(f,fieldnames=keys)
        wr.writeheader()
        wr.writerows(data)
def num(row,key):
    return float(row[key])
def med(rows,key):
    return float(np.median([num(r,key) for r in rows]))
def fmt(v,d=3):
    return f'{float(v):.{d}f}'
def fetch(batch,grid,budget):
    rows=read(HERE/batch/f'scores{grid}.csv')
    return {(r['target'],r['method']):r for r in rows if r['budget']==budget}
def compare(a,b):
    d={k:num(a,k)-num(b,k) for k in K}
    w={k:bool(d[k]>0 if k=='iou_30' else d[k]<0) for k in K}
    return dict(**{'d_'+k:v for k,v in d.items()},**{'win_'+k:int(v) for k,v in w.items()},
        strict=int(all(w.values())),three=int(all(w[k] for k in (K[0],K[2],K[3]))))
def consolidate():
    full=[];pairs=[];totals=[];mesh=[];cross=[]
    for group,methods,budgets in [('formal',M,['wall180','full','wall60','first']),('cross16',M[-3:],['full'])]:
        pub=HERE/group
        shutil.copyfile(SYN/group/'sealed.json',pub/'sealed.json')
        for budget in budgets:
            refs={grid:fetch(group,grid,budget) for grid in (24,32)}
            for c in ALL:
                for m in methods:
                    a=refs[24][c,m]
                    b=refs[32][c,m]
                    assert a['selected']==b['selected']
                    mesh.append(dict(batch=group,budget=budget,target=c,method=m,
                        **{'d_'+k:num(b,k)-num(a,k) for k in K}))
            for grid,scores in refs.items():
                origin=fetch('formal',grid,'wall180')
                for setname,cases in [('new',NEW),('all',ALL),('dev',DEV)]:
                    for m in methods:
                        current=[scores[c,m] for c in cases]
                        rec=dict(batch=group,grid=grid,budget=budget,subset=setname,method=m,n=len(current),
                            **{k:med(current,k) for k in MEAS})
                        if group=='cross16':
                            rec.update(rel_l2_native16=med(current,'rel_l2_native16'),iou_30_native16=med(current,'iou_30_native16'))
                        full.append(rec)
                    for i,j in BETTER:
                        a,b=M[i],M[j]
                        if a not in methods or b not in methods:continue
                        sub=[]
                        for c in cases:
                            rec=dict(batch=group,grid=grid,budget=budget,target=c,method=a,baseline=b,
                                **compare(scores[c,a],scores[c,b]))
                            sub.append(rec)
                            if setname=='all':pairs.append(rec)
                        totals.append(dict(batch=group,grid=grid,budget=budget,subset=setname,method=a,baseline=b,
                            n=len(sub),strict=sum(x['strict'] for x in sub),three=sum(x['three'] for x in sub),
                            **{'win_'+k:sum(x['win_'+k] for x in sub) for k in K},
                            **{'median_d_'+k:med(sub,'d_'+k) for k in K}))
                if group=='cross16':
                    for c in ALL:
                        for m in methods:
                            a=scores[c,m]
                            b=origin[c,m]
                            cross.append(dict(target=c,method=m,grid=grid,
                                 **compare(a,b),added_seconds=num(a,'wall_seconds'),coarse_seconds=num(b,'wall_seconds')))
    for name,data in [('summary',full),('paired',pairs),('paired_summary',totals),('mesh_sensitivity',mesh),('fine_recheck',cross)]:
        write(HERE/(name+'.csv'),data)
def model_logs():
    stages=[]; cie=[]; counts=[]; progress=[]
    for group,methods in [('formal',M),('cross16',M[-3:])]:
        for c in ALL:
            seeds=[]
            for m in methods:
                d=json.loads((SYN/group/'runs'/(c+'_'+m+'.json')).read_text())
                hd=d['history']
                if 'seeds' in d: seeds.append(d['seeds'])
                for i,s in enumerate(d['stages']):
                    stages.append(dict(target=c,method=m,batch=group,stage_no=i,**s))
                    if isinstance(s.get('stage'),str):
                        name=str(s['stage'])
                        if name.startswith('closer') or name=='polish16':
                            h=[e for e in hd if e['stage']==name and 'candidate_cost' in e]
                            ok=[e for e in h if e['accepted']]
                            assert len(ok)==s['accepted']
                            drops={}
                            for window in (5,20):
                                drops[f'accepted_drop_{window}']=(1.-ok[-1]['candidate_cost']/ok[-window]['current_cost']
                                        if len(ok)>=window else None)
                            selected=hd[d['selected']]
                            progress.append(dict(batch=group,target=c,method=m,stage=name,
                                selected_stage=selected['stage'],selected_here=int(selected['stage']==name),
                                last_branch=int(i==len(d['stages'])-1),stop=s['stop'],cap=s['cap'],
                                proposed=s['steps'],physical_trials=len(h),accepted=len(ok),
                                last_accepted_index=ok[-1]['i'] if ok else None,
                                last_trial_scaled_gradient=h[-1].get('gtol') if h else None,
                                cost_type='Fisher' if m=='Fisher-VNA' else 'raw',**drops))
                info=dict(target=c,method=m,batch=group,secs=d['seconds'],cpu_seconds=d['cpu_seconds'],
                      evaluations=len(hd),physical_four=sum(row['nf']==4 for row in hd),accepted=sum(row['accepted'] for row in hd),
                      last_stage=hd[-1]['stage'],stop=d['stop'],mvp=d['mvp'],
                      max_residual=max(row['max_residual'] for row in hd),selected=d['selected'],
                      direct_calls=sum('lu' in row['mode'] for row in hd),split_calls=sum('split' in row['mode'] for row in hd),
                      c128_calls=sum('c128' in row['mode'] for row in hd),
                      elapsed_read=d['read_s'],elapsed_save=d['save_s'],elapsed_startup=d['init_s'],
                      elapsed_network=sum(r['seconds'] for r in d.get('network',[])))
                if group=='formal': info.update(case_index=d['case_index'],arm_index=d['within_case_order'])
                counts.append(info)
                if 'cie_history' in d:
                    h=d['cie_history']
                    for i in (0,1):
                        rows=[z for z in h if z['stage']==i]
                        a=rows[-1]
                        for z in rows:
                            z['target']=c
                        st=d['stages'][i]
                        cie.append(dict(target=c,stage=i+1,beta=st['beta_current'],mf=st['mf'],
                              updates=st['steps'],stop=st['reason'],coefficient=a['coefficient_rms'],
                              state=a['auxiliary_state_term'],data=a['auxiliary_training_term'],
                              auxiliary_wall=a['wall_seconds'],first_audit=hd[1]['seconds'],last_audit=hd[-1]['seconds'],
                              total_wall=d['seconds'],all_physical_evaluations=len(hd),
                              minimum_rank=min(min(s['dominant_rank']) for s in d['cie_frequencies']),
                              maximum_rank=max(max(s['dominant_rank']) for s in d['cie_frequencies'])))
            if group=='formal':
                assert len(seeds)==3 and all(v==seeds[0] for v in seeds)
    write(HERE/'stages.csv',stages)
    write(HERE/'cie_stages.csv',cie)
    write(HERE/'counts.csv',counts)
    write(HERE/'convergence_audit.csv',progress)
def table():
    main=fetch('formal',24,'wall180')
    fine=fetch('cross16',24,'full')
    mesh=fetch('formal',32,'wall180')
    s=['# 逐材料配对结果','',
      '† 表示已公开的开发条件。全部八臂均在同一台 L4 上正式重跑，按同一 180 s 上限取点。训练与 H1、H2 为扣空场相对误差。时间是这一臂全部已付墙钟秒，包括超出上限的继续计算。背景列为纯空气体素的 RMS，内部列为纯内部体素的相对误差。V 列为预测体积除以真实体积，阈值 0.30。', '',
      '[主表](formal/scores24.csv) · [32³ 独立参考](formal/scores32.csv) · [附加 16³ 重验](cross16/scores24.csv) · [预算与停止](counts.csv)','']
    for c in ALL:
        s.extend(['## '+case(c),'',
            '| 方法 | 连续 | 内部 | 背景 | IoU | V | 训练 | H1 | H2 | 秒 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for m in M:
            a=main[c,m]
            kk=('rel_l2','target_interior_rel_l2','background_rms','iou_30','volume_ratio','train_delta','h1_contrast_relative','h2_contrast_relative','wall_seconds')
            s.append('| '+m+' | '+' | '.join(fmt(a[k],1 if k=='wall_seconds' else 3) for k in kk)+' |')
        s.extend(['',f'![{case(c)} 的三切面与等值面](figures/material_{c}.png)','',
            '### 同一封存材料换用 32³ 参考','',
            '| 方法 | 连续 | IoU | H1 | H2 |','|---|---:|---:|---:|---:|'])
        for m in M:
            a=mesh[c,m]
            s.append('| '+m+' | '+' | '.join(fmt(a[k]) for k in K)+' |')
        s.extend(['','### 独立 16³ 四频再拟合','',
             '主列仍按相同连续参数采样到 12³ 后与 24³ 参考比，原生 16³ 的连续误差和 IoU 另列。H1、H2 用 16³ 正演。','',
             '| 方法 | 连续 | IoU | H1 | H2 | 连续 16³ | IoU 16³ | 新增秒 |','|---|---:|---:|---:|---:|---:|---:|---:|'])
        for m in M[-3:]:
            a=fine[c,m]
            s.append('| '+m+' | '+' | '.join(fmt(a[k],1 if k=='wall_seconds' else 3) for k in K+('rel_l2_native16','iou_30_native16','wall_seconds'))+' |')
        s.append('')
    (HERE/'TABLES_ZH.md').write_text('\n'.join(s))
if __name__=='__main__':
    consolidate();model_logs();table()
