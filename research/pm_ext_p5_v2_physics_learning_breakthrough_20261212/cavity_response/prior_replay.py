"""Optional post-seal replay check vs the published direct-anchor F and C0; not part of scoring."""
from grade import *
def run():
    meta,p,_=sealed()
    assert read_json(BASE/'summary.json')['prediction_seal']
    previous=Path(os.getenv('PM_RESPONSE_HISTORY',PROJECT/'.artifacts'/BASE.parent.name/'cavity_refine'/'direct'))
    assert read_json(previous/'seal.json')['prediction_seal']
    with np.load(previous/'predictions.npz',allow_pickle=False) as f:
        assert list(f['ids'])==IDS
        result={a:{k:float(np.max(abs(p[k][:,meta['arms'].index(a)]-f[k][:,list(f['arms']).index(b)])))
                      for k in ('x','u','h1','h2')} for a,b in [('C0','C0'),('F','B')]}
    write_json(BASE/'repeated.json',result)
    print(result)
if __name__=='__main__':run()
