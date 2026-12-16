"""Reconstruct the paired claims from the trial, certificate, device and null records."""
from pathlib import Path
import csv,sys
import numpy as np
P=Path(__file__).resolve().parent
def tab(name,**filters):
    with (P/'data'/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in filters.items())]
def col(rows,k):return np.array([float(r[k]) for r in rows])
def check():
    for b,m,total,wave,passed in [('II','VPD',.52154,5,2),('II','Frozen',1.15081,0,0),('III','VPD',.43330,6,4),('III','Reverse',.44274,6,4)]:
        rows=tab('A_endpoints',band=b,method=m)
        assert len(rows)==6 and abs(np.median(col(rows,'fine_rel'))-total)<1e-5
        assert col(rows,'joint').sum()==passed and col(rows,'waves').sum()==wave
    assert len(tab('A_steps'))==2316 and len(tab('A_same_point'))==144
    assert max(col(tab('A_same_point'),'eq13_defect'))<1e-8
    assert len(tab('A_refresh',budget='45s'))==12
    for family,solver,want in [('original','RWG',[7,10]),('shared','P7',[5,7])]:
        rows=tab('B_threshold',family=family,solver=solver)
        assert len(rows)==8 and [int(col(rows,'gap_'+q).min()) for q in ('known','removed')]==want
    assert [int(tab('C_acceptance',part='exact',loss_dB=k)[0]['issued']) for k in [0,6,15]]==[835,271,0]
    row=tab('C_common',part='C',bias_bp=100,loss_dB=0)[0]
    assert [int(row[k]) for k in ['shared','old_over1','new_over1']]==[830,27,188]
    from c2_noise import phases,get
    for ix in phases(0):
        a,ok,vals,meta=get(ix)
        null=tab('C2_null',ghz=meta['ghz'],scale=meta['scale'])[0]
        for k in ('p','q','p0','q0'):
            assert abs(float(null[k+'_q99_pct'])-np.quantile(vals[k][ok],.99))<1e-10
    assert len(tab('C2_rates'))==108
    for ghz,expect in [(1.,56),(4.,1000)]:
        r=tab('C2_rates',ghz=ghz,scale=1.,layout='slot',plane='q',validation_noise=1)
        assert len(r)==1 and int(r[0]['hits'])==expect
    print('A trajectories, B envelopes, C1 matched bins and C2 calibration quantiles reproduced.')
if __name__=='__main__':check()
