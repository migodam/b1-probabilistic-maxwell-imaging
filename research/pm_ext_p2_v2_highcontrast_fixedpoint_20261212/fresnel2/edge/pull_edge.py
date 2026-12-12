"""Download our own completed private outputs with the parent archive verifier."""
from packet_edge import CACHE
import receive,argparse,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--session',required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--folder',required=True)
    p.add_argument('--log',action='store_true')
    args=p.parse_args()
    receive.OUT=CACHE
    for name in args.names:
        if not receive.fetch(name,args.config,args.session,args.folder):raise SystemExit(name+' missing')
    if args.log:
        path=CACHE/'edgeRun.log'
        tmp=path.with_suffix('.tmp')
        subprocess.run(['colab','--no-public-api','--config',str(args.config),'download','--session',args.session,
                        args.folder.rstrip('/')+'/edgeRun.log',str(tmp)],timeout=65,check=True)
        if path.exists():assert path.read_bytes()==tmp.read_bytes()
        tmp.replace(path)
if __name__=='__main__':main()

