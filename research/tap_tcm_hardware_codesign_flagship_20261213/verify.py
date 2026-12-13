"""Offline-only evidence checks, including all image metrics and stored held-out waves."""
import numpy as np,sys,json
import score as sc,score_shape,acquire,specimens,model,audit
from score import d,h,v,ins
from atlas import rows
def check():
    sc.seal()
    for key,path in [('new','seed'),('confirm','confirm_seed')]:
        x,_=acquire.truth(key)
        np.testing.assert_array_equal(x,specimens.make(int((d.DATA/f'offline/{path}.txt').read_text())))
    X=rows(d.DATA/'samples.csv');n=0
    for c in sc.conds():
        a,e,k,l,cal=c;src=sc.datafolder(*c)
        x,ids=acquire.truth(k);r=rows(src/'scores.csv')
        assert list(ids)==[q['id'] for q in r]
        waves=np.load(src/'reads.npz')
        for j,(ref,line) in enumerate(zip(x,r)):
            y=np.load(src/f'{j+1:02d}.npz')
            est=y['x'].reshape([int(line['n'])]*3)
            assert np.isfinite(est).all() and est.min()>=-1.e-8 and est.max()<=4.000001
            for key,z in d.geometry(est,ref).items():np.testing.assert_allclose(z,float(line[key]),rtol=1e-7,atol=1e-11)
            n+=1
        for s in ('','_own'):
            for code,f in [('H',3.),('O',3.6)]:
                t=ins.metal(a) if s else 'S1'
                env=ins.physical(e) if s else 'main'
                sig=np.load(d.DATA/f'offline/hold_{t}_{env}_{k}.npz')
                np.testing.assert_allclose(sig[code],sc.truth_wave(t,env,k,f))
                for noisy in ('','_obs'):
                    y=sig[code+noisy]
                    calc=[d.rel(u,w) for u,w in zip(waves[code+s],y)]
                    np.testing.assert_allclose(calc,[float(b[code+s+noisy]) for b in r],rtol=1e-7,atol=1e-11)
    assert n==len(X)
    print('Scored inversions checked',n,flush=True)
    for ch in ['','split_']:
        assert max(float(b['err_db']) for b in rows(d.DATA/(ch+'echo.csv')))<1.e-5
    for k in ['new','confirm']:
        for arm in ['S1','S2','S3','VV']:
            group=[q for q in X if q['cohort']==k and q['arm']==arm and q['loss']=='primary' and q['env']=='main']
            assert sum(int(float(q['all'])) for q in group)==dict(S1=1,S2=3,S3=3,VV=0)[arm]
    if '--arrays' in sys.argv:return
    audit.verify();audit.refit()
    for k in ['new','confirm']:
        for arm in ('S1','S2','S3','VV'):sc.summarize(arm,'main',k,'primary','empty',check=True)
        score_shape.assess(k,True)
    print('Schur / analytic Jacobian / 64 active predictions / held-out and shape replay passed.')
if __name__=='__main__':check()
