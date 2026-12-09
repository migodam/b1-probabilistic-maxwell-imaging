"""Acquire and diagnose q-tail hypotheses on the experiment-4 digital twin."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/'port_maxwell_hardware_bench_20261209'
sys.path.insert(0,str(PARENT))
from bench import STATES, get_ideal
from calibration import embedded, fit_chart, recover_series
from circuit_twin import R_DIFF, external_loads, feed, resistor_fixture
from simulate import HOLD, SIGMA, boards, loads_at, noise, wave
from touchstone_io import Z0

F = np.linspace(.5e9,4e9,141)
CAPS = [0,20,50,100,200]
REPS = 4
WORK = HERE.parents[1]/'.artifacts'/HERE.name/'tail'


def iq_input(n, c):
    y=np.zeros((len(F),n,n),complex)
    y[:,0,0]=1j*(2*np.pi*F)*Z0*c*1e-15
    return y


def transmit(online, cable, material, bank, c):
    # A shunt at an exposed q node stamps only the external q,q diagonal.
    tail=iq_input(material.shape[-1],c)
    with_tail={}
    for name,board in online.items():
        with_tail[name]=board.copy()
        n=material.shape[-1]
        with_tail[name][:,n:,n:]+=tail
    natural={s:wave(cable,with_tail[s],material) for s in (*STATES,'series','series_witness')}
    for name,extra in bank.items():
        natural[name]=wave(cable,with_tail[HOLD[name]],material+extra)
    twin={s:wave(cable,online[s],material+tail) for s in (*STATES,'series','series_witness')}
    for name,extra in bank.items():
        twin[name]=wave(cable,online[HOLD[name]],material+tail+extra)
    return natural,max(float(np.max(np.abs(natural[k]-twin[k]))) for k in twin)


def fit_target(records, old, loads, ideal, bank):
    """Every input is an observable, a known load, or the off-line board."""
    if set(records) != {*STATES, "series"}:
        raise ValueError("the fit accepts exactly the five anchors and the series arm")
    n=records['off'].shape[-1]
    predicted={key:[] for key in (*bank,'series_witness')}
    estimates=[]; ambiguous=0; fallback=0; unresolved=0
    for j in range(len(F)):
        anchors=np.stack([records[s][j] for s in STATES])
        chart,chart_info=fit_chart(loads[j],anchors,ideal[j])
        a,b=old['off'][j],old['series'][j]
        u,info=recover_series(chart,records['series'][j],a,b,np.eye(n)*R_DIFF/Z0)
        estimates.append(u)
        ambiguous+=info['distinct_competitive_passive_candidate']
        fallback+=chart_info['fallback']
        unresolved+=not(info['success'] and info['locally_identifiable'] and chart_info['success'])
        ref=embedded(a,u)
        predicted['series_witness'].append(chart.apply(embedded(old['series_witness'][j],u)-ref))
        for key,add in bank.items():
            predicted[key].append(chart.apply(embedded(a,u+add[j])+loads[j,STATES.index(HOLD[key])]-ref))
    return np.asarray(estimates),{k:np.array(v) for k,v in predicted.items()},[ambiguous,fallback,unresolved]


def receiver_noise(clean, seed):
    rng=np.random.default_rng(seed)
    return {state:noise(v,rng,SIGMA) for state,v in clean.items()}


def measure_scores(estimated, background, predicted, measured, bank):
    n=estimated.shape[-1]
    a,b=np.triu_indices(n)
    scaled=np.where(a==b,SIGMA,SIGMA/np.sqrt(2))
    def misfit(keys):
        return np.sqrt(np.mean(abs(np.stack([(predicted[k]-measured[k])[:,a,b]/scaled for k in keys]))**2))
    corrected=(estimated[:,0,0]-background[:,0,0]).imag/Z0
    dw=2*np.pi*(F-F.mean())
    slope_fF=1e15*np.dot(dw,corrected)/np.dot(dw,dw)
    g=np.linalg.eigvalsh((estimated+estimated.swapaxes(-1,-2).conj())/2)[:,0]/Z0
    return [misfit(bank),misfit(['series_witness']),slope_fF,max(0.,-g.min())]


def generate(n):
    started=perf_counter()
    online=boards(F,n,'nominal',0,jump='cap',witness=True)
    old=boards(F,n,'nominal',0,witness=True)
    wiring=feed(F,n,2)
    loads=loads_at(old,np.broadcast_to(np.eye(n),(len(F),n,n)))
    ideal=get_ideal(loads)
    bank=external_loads(F,n)
    WORK.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        case='n%d_dut%d'%(n,i+1)
        filename=WORK/f'tail_{case}.npz'
        if filename.exists():
            print(case,'cached',flush=True)
            continue
        background=resistor_fixture(F,n,i)
        target=resistor_fixture(F,n,i,True)
        clean_bg,_=transmit(online,wiring,background,bank,0.)
        clean={};witness_diffs=[]
        for c in CAPS:
            clean[c],diff=transmit(online,wiring,target,bank,c)
            witness_diffs.append(diff)
        scores=[]; labels=[]; audits=[]; arrays={}
        # An extra session on the baseline specimen supplies the online Delta Y reference.
        for r in range(REPS):
            bg=receiver_noise(clean_bg,210900+1000*n+100*i+r)
            ubg,_,bginfo=fit_target({s:bg[s] for s in (*STATES,"series")},old,loads,ideal,bank)
            arrays[f'bg_est_r{r}']=ubg
            for c in CAPS:
                # Repeated directions within a DUT are paired across capacitance, including diagnostics.
                raw=receiver_noise(clean[c],830304+1000*n+100*i+r)
                u,pred,info=fit_target({s:raw[s] for s in (*STATES,"series")},old,loads,ideal,bank)
                if c==0:
                    u0,p0,raw0,info0=u,pred,raw,info
                key=f'r{r}_c{c}'
                arrays['target_est_'+key]=u
                arrays['raw_'+key]=np.stack(list(raw.values()))
                arrays['pred_'+key]=np.stack([pred[s] for s in (*bank,'series_witness')])
                scores.append(measure_scores(u,ubg,pred,raw,bank))
                labels.append([r,c,0]);audits.append([*bginfo,*info])
                if c:
                    # Only the independently measured third arm connects the fault.
                    control=dict(raw0,series_witness=raw['series_witness'])
                    scores.append(measure_scores(u0,ubg,p0,control,bank))
                    labels.append([r,c,1]);audits.append([*bginfo,*info0])
            print(case,'complete noise',r+1,flush=True)
        tmp=filename.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,scores=scores,labels=labels,audits=audits,caps=CAPS,
                 equal_observation_max=witness_diffs,frequency=F,raw_state_names=list(raw),
                 pred_names=[*bank,'series_witness'],**arrays)
        tmp.replace(filename)
    print(n,'ports, seconds',round(perf_counter()-started,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ports',type=int,choices=[2,4],required=True)
    args=parser.parse_args()
    generate(args.ports)
