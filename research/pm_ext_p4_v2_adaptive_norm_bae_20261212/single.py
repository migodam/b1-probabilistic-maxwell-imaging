"""Compare the public single-packet API with a nominal and a fault-capable batch path."""
from pathlib import Path
import subprocess,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'.artifacts'/HERE.name
def run():
    # Fixed anonymous input. Engine only reads the legal training array and geometry.
    for key,m in [('c000','auto'),('n12_0_ideal','base')]:
        path=OUT/'single'/(key+'.npz')
        if not path.exists():
            cmd=[sys.executable,'-B','-u',HERE/'engine.py',OUT/'legal'/(key+'.npz'),path,'--grid','12','--design',OUT/'legal/design12.npz']
            task=subprocess.run(cmd,text=True,stdout=subprocess.PIPE)
            if task.returncode:
                print(task.stdout.replace('SAVED ','temporary '),flush=True);task.check_returncode()
        with np.load(path) as p,np.load(OUT/'image'/(key+'_'+m+'_mid.npz')) as z:
            print('single packet',key,str(p['path']),[float(np.max(np.abs(z[k]-p[k]))) for k in ('x','S','h1','h2')])
        print('SAVED',path.relative_to(OUT),flush=True)
if __name__=='__main__':run()
