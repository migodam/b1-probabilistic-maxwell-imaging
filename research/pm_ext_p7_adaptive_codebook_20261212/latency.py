"""Offline time margin for *fixed* realized K24 trajectories. No decision is changed here."""
import json
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from settings import SOURCE, RUN, EV, np, POOL
from io_utils import read,save
from compare import panels
from oed import prior,partials,tangent
from settings import load_states,FIT_FREQS
def loads(codes):return np.array([load_states(codes,f) for f in FIT_FREQS])
def systems(panel,rows):
    cl=[r for r in rows if r['arm']=='cl' and r['k']==24]
    cache={}
    if panel=='cavity':
        import sys
        from settings import HERE
        sys.path.insert(0,str(HERE.parent/"port_maxwell_parasitic_ceiling_break_20261209"))
        from cavity import core as c
        work=RUN/'cavity'
        legal=c.read(work/'public.npz')
        model=c.build_model(json.loads((work/'config.json').read_text()),legal)
        truth=c.read(work/'scoring.npz')['truth']
        P=c.prior(model)
    else:P=prior()
    for row in cl:
        target=row['target']
        empty,=[r for r in rows if r['arm']=='empty' and r['k']==24 and
                r['snr']==row['snr'] and r['target']==target]
        others=[z for z in cl if z['snr']==row['snr']]
        if panel=='open':
            if target not in cache:
                with np.load(SOURCE/'vault'/(target+'.npz')) as v:
                    cache[target]=tangent(v['x_projected'].ravel())[0]
            def get(src):
                with np.load(RUN/'legal'/(src['key']+'.npz')) as z:
                    codes=z['codes']
                return partials(cache[target],loads(codes)).reshape(-1,64),codes
        else:
            i=int(row['observation_index'])
            if target not in cache:cache[target]=c.z_to_s(*model.forward(truth[i].ravel(),jac=True))
            def get(src):
                ids=c.read(work/'predictions'/(src['key']+'.npz'))['code_ids']
                return c.transfer_jac(*cache[target],legal['gamma'][ids]).reshape(-1,216),legal['codes'][ids]
        J,own=get(row)
        eig=eigvalsh(J.T@J,P)
        cross=[]
        for peer in others:
            L,book=get(peer)
            assert np.array_equal(own[:8],book[:8])
            value=np.log1p(eigvalsh(L.T@L,P)/row['sigma']**2).sum()
            delta=row['logdet_truth']-value
            if peer['target']==target:assert abs(delta)<1.e-5
            cross.append(dict(panel=panel,snr=int(row['snr']),target=target,policy_from=peer['target'],
                         overlap_last16=len(set(map(tuple,own[8:]))&set(map(tuple,book[8:]))),
                         logdet=value,own_minus_peer=delta))
        yield row,empty,eig,cross
def measure():
    out=[];all_cross=[]
    for panel,rows in panels():
        if panel=='long':continue
        for a,b,eigs,cross in systems(panel,rows):
            all_cross+=cross
            thermal=b.get('thermal_sigma',b['sigma'])
            floor=b.get('model_sigma',0.)
            available=b['budget_s']-b['overhead_s']
            assert eigs.min()>-1e-10
            def diff(delay):
                q=1-delay/available
                return np.log1p(eigs*q/(thermal**2+floor**2*q)).sum()-b['logdet_truth']
            d0=diff(0)
            assert abs(d0+b['logdet_truth']-a['logdet_truth_static_sigma'])<1.e-5
            assert abs(diff(a['hold_s'])+b['logdet_truth']-a['logdet_truth'])<1.e-5
            zero=brentq(diff,0.,available) if d0>=0 else 0.
            actual=a['decision_s']
            out.append(dict(panel=panel,target=a['target'],snr=int(a['snr']),
                     static_logdet=b['logdet_truth'],design_gain=d0,can_break_even=d0>=0,
                     max_total_s=zero,mean_round_limit_ms=zero*250.,measured_total_s=actual,
                     hold_s=a['hold_s'],net_without_wait=diff(actual),net_at_reserved=diff(a['hold_s'])))
    save(EV/'latency.csv',out)
    save(EV/'crossed_books.csv',all_cross)
    for p in ('open','cavity'):
        sel=[r for r in out if r['panel']==p]
        print(p,'break-even',sum(r['can_break_even'] for r in sel),'of 12')
        for k in ('mean_round_limit_ms','measured_total_s','net_without_wait','net_at_reserved'):
            print(k,np.quantile([r[k] for r in sel if k!='mean_round_limit_ms' or r['can_break_even']],[0,.5,1]))
if __name__=='__main__':measure()
