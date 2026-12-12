"""Run one MPS worker. Exit between samples during pressure, restart only on recovery."""
from pathlib import Path
import argparse, os, subprocess, sys, time
HERE=Path(__file__).resolve().parent
ART=HERE.parents[2]/'.artifacts'/HERE.parent.name


def pressure():
    p=int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True).strip())
    return p,os.getloadavg()[0]


from sample_order import stream


def next_item(out):
    for k,(s,i) in enumerate(stream()):
        if not (out/s/f'{i:04d}.npz').is_file():
            return k
    return 230


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ART/'data')
    ap.add_argument('--handover',type=Path,default=ART/'cloud/data_handover')
    ap.add_argument('--pause',type=Path,default=ART/'cloud/data_stop_local')
    ap.add_argument('--check',type=float,default=20.)
    ap.add_argument('--load-high',type=float,default=30.)
    ap.add_argument('--load-resume',type=float,default=18.)
    a=ap.parse_args()
    clean=0
    while not a.handover.exists():
        k=next_item(a.out)
        if k==230: break
        p,avg=pressure()
        clean=clean+1 if p==1 and avg<=a.load_resume else 0
        if clean<2:
            print(time.strftime('%H:%M:%S'),'waiting',k,'pressure',p,'load',round(avg,2),flush=True)
            time.sleep(a.check)
            continue
        a.pause.unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'resume',k,'pressure',p,'load',round(avg,2),flush=True)
        job=subprocess.Popen(['nice','-n','10',sys.executable,'-u','-B',str(HERE/'generate.py'),
                '--out',str(a.out),'--device','mps','--start',str(k),'--pause-file',str(a.pause)])
        while job.poll() is None:
            p,avg=pressure()
            if a.handover.exists() or p>1 or avg>=a.load_high:
                a.pause.touch()
                print(time.strftime('%H:%M:%S'),'pause at boundary',next_item(a.out),'pressure',p,
                      'load',round(avg,2),flush=True)
                job.wait()
                break
            time.sleep(3)
        if job.returncode:
            raise SystemExit(job.returncode)
        clean=0
    print(time.strftime('%H:%M:%S'),'MPS released at stream offset',next_item(a.out),flush=True)

if __name__=='__main__':
    main()
