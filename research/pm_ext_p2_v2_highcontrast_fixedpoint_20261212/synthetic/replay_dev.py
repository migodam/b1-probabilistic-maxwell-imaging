"""Replay an archived development stage in an isolated child of the experiment tree."""
from pathlib import Path
import subprocess,sys,tarfile,argparse,shutil,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SYN=ROOT/'.artifacts'/HERE.parent.name/'synthetic'
SHAPE=['Shape-LM','Shape-Soft','Shape-Port']
VOXEL=['DBIM-LM','Fisher-VNA','Soft-Wave','Port-Wave']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',choices=['dev1','dev2','dev3','dev4'])
    args=parser.parse_args()
    b=args.batch
    work=SYN/'replays'/b
    work.mkdir(parents=True,exist_ok=False)
    code=work/HERE.relative_to(ROOT)
    output=work/SYN.relative_to(ROOT)
    def extract(name):
        with tarfile.open(SYN/b/name) as tar:tar.extractall(work,filter='data')
    def run(prog,*args):
        subprocess.run([sys.executable,'-u',str(code/prog),*args],cwd=work,check=True)
    extract('online.tar.gz')
    if b=='dev1':
        run('search.py')
        extract('forecast_bundle.tar.gz')
        run('forecast.py','--batch',b)
    elif b in ('dev2','dev3'):
        methods=SHAPE if b=='dev2' else VOXEL
        run('campaign.py','--batch',b,'--methods',*methods)
        run('forecast.py','--batch',b,'--methods',*methods)
    else:
        shutil.copytree(SYN/'dev2'/'runs',output/'dev2'/'runs')
        run('cross.py','--batch',b)
    seal=output/b/'sealed.json'
    print('completed',seal,hashlib.sha256(seal.read_bytes()).hexdigest())
if __name__=='__main__':main()
