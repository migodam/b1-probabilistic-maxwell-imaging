"""Run a single acquisition with an RSS limit and retain the resource receipt."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

out=Path(sys.argv[1])
limit=float(sys.argv[2])
cmd=sys.argv[3:]
start=time.monotonic()
high=0
high_footprint=0
proc_library=ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform=="darwin" else None
environment=os.environ.copy()
with out.with_suffix('.log').open('w') as log:
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=environment)
    while proc.poll() is None:
        result=subprocess.run(['ps','-p',str(proc.pid),'-o','rss='],capture_output=True,text=True).stdout.strip()
        if result:
            high=max(high,int(result)*1024)
            if proc_library:
                info=ctypes.create_string_buffer(512)
                if proc_library.proc_pid_rusage(proc.pid,2,ctypes.byref(info))==0:
                    physical=ctypes.cast(ctypes.byref(info,16),ctypes.POINTER(ctypes.c_uint64))[7]
                    high_footprint=max(high_footprint,physical)
            if max(high,high_footprint)>limit*2**30:
                proc.terminate()
                break
        time.sleep(.45)
    code=proc.wait()
out.with_suffix('.resources.json').write_text(json.dumps(dict(returncode=code,peak_sampled_rss_GiB=high/2**30,peak_sampled_physical_GiB=high_footprint/2**30,
        seconds=time.monotonic()-start,limit_GiB=limit,cmd=cmd),indent=2)+'\n')
sys.exit(code)
