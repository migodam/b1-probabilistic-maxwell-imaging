"""Independent four-fault test. Separate acquisition, single-packet inference and scoring."""
import fresh,reference,image_run
from budget import fixed
from engine import public,scan
from image_run import *
J=OUT/'four'
def announce(p):
    print('SAVED',p.relative_to(OUT),flush=True)
def acquire(i):
    fresh.J=J
    fresh.acquire(i)
    d=public(OUT/'legal/design12.npz')
    original=public(J/'packets'/f'u{i}_coded.npz')
    v=public(J/'vault'/f'u{i}.npz')
    rng=np.random.default_rng(66120261212+i)
    code=d['codes'].copy()
    where=rng.choice(24,size=4,replace=False);h=rng.integers(0,12,size=4);jump=rng.integers(1,3,size=4)
    code[where,h]=(code[where,h]+jump)%3
    def sim(q):
        g=np.stack([load_states(q,f,v['tolerance']) for f in FREQUENCIES])
        return training(v['fine_s'][:4],g,'coded')
    delta=sim(code)-sim(d['codes'])
    assert np.count_nonzero(np.any(delta!=0,axis=(0,2,3)))==4
    y=original['y']+delta
    save(J/'vault'/f'c{i}.npz',code=code,delta=delta,ports=h,codes=where,increment=jump)
    save(J/'observed'/f'c{i}.npz',y=y,sigma=original['sigma'])
def fit(i):
    image_run.OUT=J;reference.OUT=J
    d=public(OUT/'legal/design12.npz');write_npz(J/'legal/design12.npz',**d)
    key=f'c{i}';p=public(J/'observed'/(key+'.npz'))
    dec=J/'decisions'/(key+'.npz')
    if not dec.exists():save(dec,**scan(p['y'],float(p['sigma']),d))
    else:announce(dec)
    result=public(dec)
    save(J/'legal'/(key+'.npz'),**p,gamma=result['gamma'],weights=np.ones((4,24)))
    reference.run(i,i+1)
    announce(J/'image'/f'{key}_base_heat.npz')
    for method in ('base','auto'):
        image_run.fit_one(key,12,'coded',method,['mid'])
        for arm in ('cool','mid'):announce(J/'image'/f'{key}_{method}_{arm}.npz')
        fixed(J,key,method)
if __name__=='__main__':
    hardware()
    for i in range(300,306):{'acquire':acquire,'fit':fit}[sys.argv[1]](i)

