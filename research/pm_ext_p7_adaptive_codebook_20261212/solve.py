"""Final estimation is blind to all hidden data and policy state."""
import accelerate
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from settings import RUN,SOURCE,manifest,stem,np,write_npz,write_json
from final_fit import fit

def work(pair):
    key,cap=pair
    folder='pred' if cap==16 else 'long'
    path=RUN/folder/f'{key}.npz'
    if path.is_file():
        return key,'exists'
    with np.load(RUN/'legal'/f'{key}.npz') as r, np.load(SOURCE/'legal/design.npz') as d:
        result=fit(r['codes'],r['y'],float(r['sigma']),d['codes'],(7,9,cap))
    write_npz(path,**result)
    return key,round(result['fit_s']+result['predict_s'],3),result['nfev'],result['max_resid']

def required(cap):
    return [stem(*m) for m in manifest() if cap==16 or
            (m[2] in ('cl','empty','random') and m[3]==24)]

def seal(cap):
    folder='pred' if cap==16 else 'long'
    files=[]
    for key in required(cap):
        p=RUN/folder/f'{key}.npz'
        with np.load(p) as r:
            assert r['h1'].shape==(4,24,2,4) and r['h2'].shape==(24,4,4)
            for x in ['x','h1','h2','train_pred','x8']:
                assert np.isfinite(r[x]).all()
            assert float(r['max_resid']) < 1.e-5 and r['stage_caps'][-1]==cap
        files.append(str(p.relative_to(RUN)))
    write_json(RUN/(folder+'_seal.json'),dict(complete=True,files=files,count=len(files),cap=cap))
    print('sealed',folder,len(files))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--cap',type=int,choices=(16,40),default=16)
    parser.add_argument('--filter',default='')
    parser.add_argument('--available',action='store_true')
    parser.add_argument('--seal',action='store_true')
    a=parser.parse_args()
    if a.seal:
        seal(a.cap)
    else:
        keys=[key for key in required(a.cap) if a.filter in key and
              (not a.available or (RUN/'legal'/f'{key}.npz').exists())]
        start=time.perf_counter()
        with ProcessPoolExecutor(a.workers) as executor:
            jobs=[executor.submit(work,(key,a.cap)) for key in keys]
            for i,j in enumerate(as_completed(jobs)):
                print(i+1,len(keys),round(time.perf_counter()-start,2),*j.result(),flush=True)
