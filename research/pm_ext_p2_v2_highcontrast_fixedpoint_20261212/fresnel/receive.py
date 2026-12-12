"""Local-only transfer verification of our own job outputs. No token access in this script."""
import argparse,hashlib,json,os,subprocess,time,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]/'.artifacts'/HERE.parent.name
OUT=BASE/'fresnel'
def fetch(name,cfg,session,folder):
    cmd=['colab','--no-public-api','--config',str(cfg),'download','--session',session]
    remote=folder.rstrip('/')+'/'+name+'.zip'
    tmp=OUT/(name+'.part')
    try:
        p=subprocess.run([*cmd,remote,str(tmp)],text=True,capture_output=True,timeout=65)
    except subprocess.TimeoutExpired:return False
    if p.returncode or not tmp.is_file():
        print(name,'not ready');return False
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for k in z.namelist():
            path=Path(k)
            if path.is_absolute() or '..' in path.parts or path.suffix not in ('.npz','.json','.log'):
                raise ValueError(k)
            if path.parts[0] not in ('official','pilotB','pilotC','pilotD','pilotE',
                                    'pilotB.log','pilotC.log','pilotD.log','pilotE.log'):raise ValueError(k)
            if (OUT/path).is_file() and hashlib.sha256((OUT/path).read_bytes()).digest()!=hashlib.sha256(z.read(k)).digest():
                if path.suffix!='.log':raise ValueError('archive collision '+k)
        z.extractall(OUT)
    print(name,'verified',tmp.stat().st_size,hashlib.sha256(tmp.read_bytes()).hexdigest(),flush=True)
    tmp.unlink()
    return True
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--config',type=Path,default=BASE/'runtime_private.json')
    parser.add_argument('--session',default='p2v2main')
    parser.add_argument('--folder',default='/content/p2fresnel')
    parser.add_argument('--tries',type=int,default=3)
    a=parser.parse_args()
    for name in a.names:
        for n in range(a.tries):
            if fetch(name,a.config,a.session,a.folder):break
            if n+1<a.tries:time.sleep(4)
        else:print(name,'incomplete')
if __name__=='__main__':main()

