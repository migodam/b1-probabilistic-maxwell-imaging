"""Close and audit the released primary and secondary groups, then score every endpoint."""
from pathlib import Path
import time,json,sys,subprocess,datetime,os
U=Path(__file__).resolve().parent
E=U/'evidence'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def execute():
    start=time.perf_counter()
    times=[]
    for cmd in ('supplement.py audit','seal.py','offline.py','hardware.py','supplement.py score',
                'tables.py','costs.py'):
        program,*args=cmd.split()
        before=time.perf_counter();utc=stamp()
        subprocess.run([sys.executable,'-B',str(U/program),*args],check=True)
        times.append(dict(command=cmd,start_utc=utc,end_utc=stamp(),wall_s=time.perf_counter()-before))
    (E/'execution.json').write_text(json.dumps(dict(operations=times,wall_s=time.perf_counter()-start),indent=2)+'\n')
if __name__=='__main__':execute()
