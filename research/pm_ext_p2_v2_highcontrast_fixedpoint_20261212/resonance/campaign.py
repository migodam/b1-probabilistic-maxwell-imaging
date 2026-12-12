"""Predeclared order. One fit at a time in the same Python environment."""
import sys,subprocess,platform,time
from pathlib import Path
import scipy,numpy
d=Path(__file__).resolve().parent
def run(argv):
    print(argv,time.asctime(),flush=True)
    subprocess.run([sys.executable,'-B','-u',str(d/argv[0]),*argv[1:]],check=True)
if __name__=='__main__':
    print(platform.platform(),sys.version,scipy.__version__,numpy.__version__)
    run(['acq_bundle.py','fresh'])
    run(['run.py','blind','--cohort','fresh'])
    run(['run.py','known','--cohort','fixed'])
    print('campaign complete',time.asctime())

