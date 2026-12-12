"""Independent, bounded single-thread workers for Colab CPU, all logs name the resulting artifact."""
from pathlib import Path
import sys,os,subprocess
from concurrent.futures import ThreadPoolExecutor
os.environ['PM_DEVICE']='cpu'
HERE=Path(__file__).resolve().parent
def job(task):
    call=[sys.executable,'-B','-u',str(HERE/task[0]),*map(str,task[1:])]
    subprocess.run(call,check=True)
def main(k,plan):
    if hasattr(os,'nice'):os.nice(6)
    with ThreadPoolExecutor(max_workers=k) as workers:
        for key in plan:
            if key=='path':
                todo=[('integrate.py',f'{n},8,'+','.join(str(i) for i in range(j,j+3))) for n in (12,16) for j in (0,3,6,9)]
            elif key in ('acquire','invert'):todo=[('nulls.py',key,j,j+3) for j in (100,103,106,109)]
            elif key=='heat':todo=[('reference.py',j,j+6) for j in range(0,36,6)]
            else:raise ValueError(key)
            print('begin',key,flush=True)
            for _ in workers.map(job,todo):pass
            print('done',key,flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2:])
