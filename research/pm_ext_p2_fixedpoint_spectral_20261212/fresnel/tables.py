"""Regenerate paired numeric tables from evidence CSV files."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
EV=D/'evidence'
def data(n):
    with (EV/f'{n}.csv').open() as f:return list(csv.DictReader(f))
LABEL={'DBIM':'DBIM–LM','CIE-I':'FFT-CIE-I','PS-CIE-I':'PS-CIE-I','CIE':'CIE + LM',
       'PS-CIE':'PS-CIE + LM','DR':'Cayley + LM','Port-DR':'Port-DR + LM',
       'cie':'FFT-CIE-I','dbim':'DBIM–LM','dbim_continuation':'DBIM–LM 续推'}
NAME={'target-01':'TwoCubes','target-03':'CubeSpheres'}
def n(r,c,d=3):return f'{float(r[c]):.{d}f}'
def pc(r,c,d=2):return f'{100*float(r[c]):.{d}f}%'
def vals(r,*cols):return [pc(r,k) for k in cols]
def table(head,rows):
    def row(line):return '| '+' | '.join(map(str,line))+' |'
    return '\n'.join([row(head),row(['---']*len(head)),*map(row,rows)])
def make():
    primary=data('summary');tabs={}
    tabs['summary']=table(['实物','方法','训练 PP','同频 TP','5.25 TP','带外 PP','带外 TP','材料相对误差','IoU'],
        [[r['target'],LABEL[r['arm']],*vals(r,'fit','cross_only_rel','in_tp_rel','out_pp_rel','out_tp_rel',
        'real_contrast_relative_l2'),n(r,'iou_in_box')] for r in primary])
    tabs['volume']=table(['实物','方法','纯内部 RMSE','纯背景 RMS','预测体积 cm³','峰值 εᵣ'],
        [[r['target'],LABEL[r['arm']],n(r,'inside_pure_real_permittivity_rmse'),
          n(r,'outside_pure_real_permittivity_rms_over_air',4),f"{float(r['estimated_measure'])/1000:.2f}",
          f"{1+maxval(r):.2f}"] for r in primary])
    tabs['cost']=table(['实物','方法','计算秒','CPU 秒','已付更新','接纳/审计','选中步','选中秒','读出秒','结束原因'],
        [[r['target'],LABEL[r['arm']],n(r,'wall',1),n(r,'cpu',1),r['steps'],r['accepted']+'/'+r['audits'],
          r['best_step'],n(r,'best_s',1),n(r,'readout_s',1),r['stop']] for r in primary])
    tabs['old']=table(['实物','历史 T4 方法','训练 PP','带外 TP','材料相对误差','IoU','训练秒'],
        [[r['target'],LABEL[r['arm']],*vals(r,'fit','out_tp_rel','real_contrast_relative_l2'),
          n(r,'iou_in_box'),n(r,'wall',1)] for r in data('original_t4')])
    tabs['matched']=table(['实物','方法','共同步','选中步','训练 PP','带外 TP','材料相对误差','IoU'],
        [[r['target'],LABEL[r['arm']],r['max_step'],r['selected_step'],*vals(r,'train','out_tp','chi'),n(r,'iou',4)]
         for r in data('paired_cie') if r['max_step']!='1']+
        [[r['target'],LABEL[r['arm']],r['largest_common'],r['paired_accepted'],*vals(r,'train','out_tp','chi'),n(r,'iou',4)]
         for r in data('paired_steps') if r['paired_accepted']==r['largest_common']])
    tabs['spectra']=table(['实物','参考','∥Gᵥ∥₂','λmin(Im Gᵥ)','Born','CIE 6','CIE 0.5','PR','DR'],
        [[NAME[r['target']],{'virtual':'虚拟','open':'开路'}[r['reference']],n(r,'G_norm2',4),n(r,'min_Im_G',5),
          *[n(r,'rho_'+k,5) for k in ['Born','CIE6','CIE','PR','DR']]] for r in data('spectrum')])
    return tabs
def maxval(r):
    import numpy as np
    with np.load(EV/'materials.npz') as f:
        t=next(s for s in NAME if NAME[s]==r['target'])
        return float(f[t+'_'+r['arm']].max())
if __name__=='__main__':
    with (EV/'tables.md').open('w') as fp:
        for title,text in make().items():fp.write('## '+title+'\n\n'+text+'\n\n')
