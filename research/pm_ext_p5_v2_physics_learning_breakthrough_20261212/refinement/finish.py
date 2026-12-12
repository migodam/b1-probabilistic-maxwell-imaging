"""Replay offline analysis in the required order. No access to released labels from the online runner."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,subprocess,time,json
root=Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
def now():return datetime.now(timezone.utc).isoformat()
def main():
    cmds=['close.py','grade.py','accounts.py','mechanism.py','tables_new.py','readers.py','charts.py']
    runs=[]
    for c in cmds:
        begin=now();t=time.perf_counter()
        subprocess.run([sys.executable,'-B','-u',str(root/c)],check=True)
        runs.append(dict(command=c,start=begin,end=now(),wall_s=time.perf_counter()-t))
    trace=root/'evidence/replay.json'
    if not trace.exists():trace.write_text(json.dumps(runs,indent=2)+'\n')
if __name__=='__main__':main()
