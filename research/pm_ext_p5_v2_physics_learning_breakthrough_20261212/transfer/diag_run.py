"""Offline phase on an independent accelerator. No scored labels before the suggestion seal."""
from pathlib import Path
import shutil,os,sys,time,zipfile,subprocess
from offline_packet import K,U,ROOT,Z,make_diagnostic,save
def main(kind,where):
    wd=where/kind
    wd.mkdir(parents=True,exist_ok=False)
    make_diagnostic(wd/'input.zip',kind)
    with zipfile.ZipFile(wd/'input.zip') as f:f.extractall(wd/'device')
    log=wd/'progress.log'
    with log.open('w') as out:
        subprocess.run([sys.executable,'-Bu',str((Z/'offline_kernel.py').relative_to(ROOT)),kind,'results.zip'],
                        cwd=wd/'device',stdout=out,stderr=subprocess.STDOUT,check=True)
    save(wd/'device'/'results.zip',kind)
    (K/'logs').mkdir(exist_ok=True,parents=True)
    shutil.copyfile(log,K/'logs'/(kind+'.log'))
if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]).resolve())
