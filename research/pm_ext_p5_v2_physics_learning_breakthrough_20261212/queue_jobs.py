"""Capacity-aware local queue. No case scores, labels or training targets enter its scheduling decisions."""
from ports import *
import time,subprocess,argparse
def pressure():
    if sys.platform!='darwin':return 1
    return int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
def run(args):
    spec=json.loads((E/'lock.json').read_text())
    budget=args.fraction
    assert 0<budget<=1.
    t=clock();charged=0.
    for i in map(int,args.indices.split(',')):
        for sn in map(int,args.db.split(',')):
            arms=args.arms.split(',')
            order=(int(sn==80)+i)%len(arms)
            for arm in arms[order:]+arms[:order]:
                out=J/'panel'/f'{TARGETS[i]}_{sn}_{arm}.json'
                if out.is_file():continue
                while True:
                    if (J/'temp'/'pause_queue').exists():return
                    if pressure()==1 and (clock()-t)*budget>=charged:break
                    time.sleep(8.)
                print(time.strftime('%H:%M:%S'),'start',i,sn,arm,'os_load',round(os.getloadavg()[0],2),flush=True)
                cmd=[sys.executable,'-u',str(U/'experiment.py'),'--split','panel','--model',spec['model'],
                     '--policy',str(E/'policy.json'),'--backend','mps','--indices',str(i),'--db',str(sn),'--arms',arm]
                tic=os.times()
                subprocess.run(cmd,check=True)
                now=os.times()
                charged+=now.children_user+now.children_system-tic.children_user-tic.children_system
                assert out.is_file()
                print(time.strftime('%H:%M:%S'),'charged CPU',round(charged,1),'elapsed',round(clock()-t,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--indices',required=True)
    ap.add_argument('--db',default='70,80')
    ap.add_argument('--arms',required=True)
    ap.add_argument('--fraction',type=float,default=.23)
    run(ap.parse_args())
