"""Post-seal sensitivity to final solver budget for shorter CL and three 24-code references."""
from settings import RUN,manifest,stem,write_json,np
from solve import work
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter
import os
def additional():
    return [stem(*m) for m in manifest() if
        (m[2]=='cl' and m[3]<24 and m[4]==2*m[3]) or
        (m[2] in ('archive','oracle','empty_pad') and m[3]==24)]
def run():
    tic=perf_counter()
    keys=additional()
    assert len(set(keys))==len(keys)==60
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','5'))) as pool:
        jobs=[pool.submit(work,(k,40)) for k in keys]
        for i,task in enumerate(as_completed(jobs)):
            print(i+1,len(jobs),round(perf_counter()-tic,2),*task.result(),flush=True)
    files=[]
    for key in keys:
        p=RUN/'long'/(key+'.npz')
        with np.load(p) as r, np.load(RUN/'pred'/p.name) as old:
            assert r['h1'].shape==(4,24,2,4) and r['h2'].shape==(24,4,4)
            assert all(np.isfinite(r[q]).all() for q in ('x','h1','h2','train_pred','x8'))
            assert r['max_resid']<1e-5 and r['stage_caps'][-1]==40
            n=len(old['trial_cost'])
            np.testing.assert_allclose(r['trial_cost'][:n],old['trial_cost'],rtol=1.e-10,atol=1.e-12)
            np.testing.assert_array_equal(r['trial_accepted'][:n],old['trial_accepted'])
        files.append(str(p.relative_to(RUN)))
    write_json(RUN/'extra_seal.json',dict(complete=True,files=files,count=60,cap=40,
                wall_s=perf_counter()-tic))
    print('sealed',len(files))
if __name__=='__main__':run()
