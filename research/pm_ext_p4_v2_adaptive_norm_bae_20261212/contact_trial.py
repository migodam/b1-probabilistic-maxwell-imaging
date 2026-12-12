"""Exercise the independent four-fault input through the public CLI outside the study tree."""
from pathlib import Path
import sys,subprocess,tempfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'.artifacts'/HERE.name
if __name__=='__main__':
    f=OUT/'single'/'c300_contact.npz'
    if not f.exists():
        f.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            subprocess.run([sys.executable,'-B','-u',HERE/'engine.py',OUT/'four/observed/c300.npz','new.npz',
                '--design',OUT/'legal/design12.npz','--grid','12','--contact-refine'],check=True,cwd=tmp)
            (Path(tmp)/'new.npz').replace(f)
    print('SAVED',f.relative_to(OUT),flush=True)
