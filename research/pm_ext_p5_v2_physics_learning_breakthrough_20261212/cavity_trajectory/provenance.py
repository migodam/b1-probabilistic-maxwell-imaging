"""Offline verification of the deterministic confirmation specimen and every random draw."""
from grade import *
from develop_inputs import specimen
def complex_noise(rng,size):
    return rng.standard_normal(size)+1j*rng.standard_normal(size)
def upper_noise(rng,patterns):
    i,j=np.triu_indices(4)
    packet=np.zeros((patterns,4,4),dtype=complex)
    packet[:,i,j]=packet[:,j,i]=complex_noise(rng,(patterns,10))
    return packet
def run():
    seal,p,_=sealed()
    assert read_json(BASE/'summary.json')['score_epoch_s']>=seal['forecast_at_epoch_s']
    legal=read_npz(OUTPUT/'confirmation'/'legal.npz')
    ref=read_npz(OUTPUT/'confirmation'/'sealed.npz')
    assert list(ref['objects'])==list(legal['objects'])==NEW
    rows=[]
    for i,seed in enumerate(SEEDS):
        k=i%4
        shape=specimen(k,seed-806052-k)
        assert ref['seeds'][i]==seed
        rng=np.random.default_rng(seed+1900)
        code=rng.integers(0,3,(20,8));new=rng.integers(0,3,(8,8))
        tol=rng.uniform(.995,1.005,(8,3,3))
        y=ref['wave_clean'][i]+sigma()*upper_noise(rng,20)
        h1=ref['h1_clean'][i]+HOLDOUT_SIGMA*complex_noise(rng,(2,4))
        h2=ref['h2_clean'][i]+HOLDOUT_SIGMA*upper_noise(rng,8)
        pairs=dict(material=(shape,ref['truth_fine'][i]),mean=(avg(shape),ref['truth'][i].ravel()),
          code=(code,legal['code'][i]),new_design=(new,ref['h2_code'][i]),
          nominal=(loads(code,ron=2.,loss=2.),legal['gamma'][i]),tolerance=(tol,ref['tolerance'][i]),
          observation=(y,legal['y'][i]),h1=(h1,ref['h1_raw'][i]),h2=(h2,ref['h2_raw'][i]))
        gaps={key:float(np.max(abs(a-b))) for key,(a,b) in pairs.items()}
        assert max(gaps.values())<1.e-10
        rows.append(dict(object_id=NEW[i],seed=seed,k=k,**gaps))
    save_csv(BASE/'generator.csv',rows)
    print('6 confirmation inputs matched',max(max(float(x) for x in list(r.values())[3:]) for r in rows))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
