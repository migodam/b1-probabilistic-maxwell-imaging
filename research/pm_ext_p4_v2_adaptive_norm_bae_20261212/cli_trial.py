"""Run the public optional path in a fresh working directory outside .artifacts."""
from pathlib import Path
import tempfile,subprocess,sys,numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];OUT=ROOT/'.artifacts'/HERE.name
def run():
    key='n12_0_ideal'
    dest=OUT/'single'/(key+'_adapt.npz')
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            args=[sys.executable,'-B','-u',HERE/'engine.py',OUT/'legal'/(key+'.npz'),'point.npz','--grid','12',
                  '--design',OUT/'legal/design12.npz','--refine']
            subprocess.run(args,cwd=folder,check=True)
            (Path(folder)/'point.npz').replace(dest)
    with np.load(dest) as p,np.load(OUT/'refine'/(key+'_base_adapt.npz')) as z:
        assert int(p['m'])==int(z['m']) and int(p['trigger'])==int(z['trigger'])
        print('refined single packet',key,str(p['path']),[float(np.max(abs(p[k]-z[k]))) for k in ('x','S','h1','h2')],flush=True)
    print('SAVED',dest.relative_to(OUT),flush=True)
if __name__=='__main__':run()

