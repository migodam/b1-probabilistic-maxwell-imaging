"""Read small public tables, recompute the paired primary tests and inspect raw criteria.
Only the Python standard library is needed. For array-level replay use grade.py.
"""
from pathlib import Path
from math import comb,isclose,isfinite
from statistics import median
import csv
E=Path(__file__).resolve().parent/'evidence'
def read(name):
    with (E/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def passed(x):
    return int(float(x['fine_rel'])<.5 and float(x['fine_iou'])>.50 and max(float(x['H1']),float(x['H2']))<.30)
def both(table):
    k=0
    for key,expected in table:
        scores=read(key)
        assert len(scores)==2*expected
        unique={(r['reference'],r['target'],r['method']) for r in scores}
        assert len(unique)==len(scores)
        traces={(r['target'],r['method']):r for r in read(key+'_trace') if int(r['selected'])}
        assert len(traces)==expected
        for r in scores:
            t=traces[r['target'],r['method']]
            assert int(r['pass_fine'])==passed(r)
            assert int(r['selected'])==int(t['index'])
            assert isclose(float(r['train']),float(t['best']),rel_tol=2.e-9)
            assert float(r['selected_s'])<=float(r['budget'])
            assert float(r['residual'])<1.e-8 and float(r['fitn_gap'])<1.e-8
            assert isclose(float(r['pole_gap'])**2,(float(r['pred_pole_re'])-float(r['true_pole_re']))**2+
                 (float(r['pred_pole_im'])-float(r['true_pole_im']))**2,rel_tol=1.e-9,abs_tol=1.e-20)
            for metric in ['fine_rel','fine_inside','fine_background','fine_vol','H1','H2','fine_iou','fitn']:
                assert isfinite(float(r[metric]))
        k+=expected
    print(k,'sealed decisions,',2*k,'primary and re-integrated reference scores')
def comparison(key,baseline):
    rows=[r for r in read(key) if r['reference']=='32']
    def byarm(m):return {r['target']:r for r in rows if r['method']==m}
    main=byarm('SoftPort');ref=byarm(baseline)
    assert main.keys()==ref.keys()
    diff=[passed(main[i])-passed(ref[i]) for i in main]
    win,lose=diff.count(1),diff.count(-1)
    n=win+lose
    pv=min(1.,2*sum(comb(n,j) for j in range(min(win,lose)+1))/2**n)
    registered,=[r for r in read(key+'_paired') if int(r['primary'])]
    assert int(registered['wins'])==win and int(registered['losses'])==lose
    assert isclose(float(registered['p_two_sided']),pv)
    print(key,baseline,'W/L/tie',win,lose,diff.count(0),'two-sided p',pv)
    for m in ['SoftPort','Port','Soft','DBIM','Fisher','CIE']:
        g=list(byarm(m).values())
        print(m,sum(map(passed,g)),'/',len(g),*(f"{median(float(r[k]) for r in g):.6g}" for k in ('fine_rel','fine_iou','H1','H2')))
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    both([('dev1',15),('dev2',15),('dev3',18),('blind',120),('known',90),('swaps',72),('confirm',100),('allfreq',24),('cross',68),('order_fresh',24),('order_challenge',18)])
    comparison('blind','DBIM')
    comparison('confirm','CIE')
    assert max(float(r['identity']) for r in read('directions'))<1.e-10
    assert max(float(r['delta']) for r in read('prefix')+read('replay')+read('cross_prefix')+read('confirm_prefix')+read('order_replay'))<1.e-8
    for r in read('spectra'):assert float(r['DR'])<=float(r['DR_norm'])+1.e-10 and float(r['DR_norm'])<1
    for r in read('bright_bound'):
        assert isclose(float(r['minimum']),float(r['two_mode']),abs_tol=1.e-10)
    for r in read('threshold'):
        assert max(abs(float(r[k])-float(r['formula'])) for k in ['quadratic','two_mode'])<1.e-10
    assert len(read('replay'))==196 and len(read('cross_prefix'))==68
    assert len([r for r in read('prefix') if r['cut']=='end'])==258
    for r in read('common_prediction')+read('challenge_bounds'):
        z=float(r['difference'])/(float(r['L24'])+float(r['L32']))
        assert isclose(z,float(r['minimax']))
    assert len(read('confirm_remesh'))==200
    order={(r['cohort'],r['target'],r['method']) for r in read('order_replay')}
    assert len(order)==42 and order=={(r['cohort'],r['target'],r['method']) for r in read('order_fresh')+read('order_challenge')}
    audit={(r['batch'],r['target'],r['method']) for r in read('replay')}
    for b in ('swaps','allfreq','confirm'):
        assert {(b,r['target'],r['method']) for r in read(b)}=={t for t in audit if t[0]==b}
    x={(r['target'],r['method']) for r in read('cross_prefix')}
    assert x=={(r['target'],r['method']) for r in read('cross')}
    cases=[r for r in read('family_decisions') if r['batch']=='swaps']
    assert len(cases)==72 and all(r['correct']==r['pass_fine'] for r in cases)
    print('Directions, replays, spectral bounds, grid floors and cross-stage decisions agree.')
if __name__=='__main__':verify()

