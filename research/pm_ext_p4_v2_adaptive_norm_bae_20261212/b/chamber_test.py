"""Optional one-packet check of the study-level engine after merging the complete fit."""
from pathlib import Path
import sys,os,tempfile,subprocess,json,time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path(os.getenv('B2_OUT',ROOT/'.artifacts'/HERE.parent.name/'b'))
ENGINE=HERE.parent/'engine.py'

def main():
    assert (OUT/'seal.json').is_file() and (OUT/'seal8.json').is_file()
    token='07'
    start=time.perf_counter()
    ref=OUT/'fit'/(token+'_1_adaptive.npz')
    packet=OUT/'legal'/(token+'.npz')
    record=dict(token=token,nfreq=1)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        output=Path(temp)/'test.npz'
        subprocess.run([sys.executable,'-B',str(ENGINE),str(packet),str(output),'--bands','1'],check=True)
        with np.load(ref,allow_pickle=False) as target,np.load(output,allow_pickle=False) as result:
            for k in ('x','S','prediction','gamma'):
                q=result[k];p=target[k]
                assert q.shape==p.shape
                record[k+'_rel']=float(np.linalg.norm(q-p)/np.linalg.norm(p))
            record['engine_s']=float(result['total_wall'])
    record['wall_s']=time.perf_counter()-start
    print('one packet',json.dumps(record),flush=True)
    (OUT/'b_engine.json').write_text(json.dumps(record,indent=2)+'\n')
    assert max(v for k,v in record.items() if k.endswith('_rel'))<1e-9

if __name__=='__main__':main()
