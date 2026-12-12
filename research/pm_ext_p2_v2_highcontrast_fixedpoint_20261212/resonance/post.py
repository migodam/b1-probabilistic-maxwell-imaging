"""Offline controls after both official campaigns have sealed and scored."""
from run import ROOT,bundle
import noise,mechanism,prefix
import time
if __name__=='__main__':
    assert all((ROOT/k/'scores.csv').is_file() for k in ['known','blind'])
    for job,key in [(noise,'noise'),(mechanism,'spectra'),(prefix,'prefix')]:
        start=time.perf_counter()
        if not (ROOT/f'post/{key}.csv').exists() or key=='prefix':job.run()
        print('done',key,time.perf_counter()-start,flush=True)
    bundle('post')
