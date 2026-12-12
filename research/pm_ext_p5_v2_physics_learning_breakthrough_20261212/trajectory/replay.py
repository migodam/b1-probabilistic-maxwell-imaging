"""One fresh deployment directory per stage. Run where CUDA is available. See HANDOFF_ZH.md."""
from pathlib import Path
import argparse,sys,subprocess,shutil,zipfile,time
from packet import Z,U,K,ROOT,make,receive
import packet_parent

steps=dict(hardware=('hardware',0,10),leftfit=('fit',0,100),rightfit=('fit',100,200),fitnet=('learn',0,1),develop=('dev',0,15),
           mainpanel=('old',0,6),contrast=('strong',0,6),pressure=('stress',0,5))
def launch(label,base):
    run=base/label
    run.mkdir(parents=True,exist_ok=False)
    folder=run/'run'
    bundle=run/'input.zip'
    if label=='parent':
        packet_parent.make(bundle)
        command=[sys.executable,'-Bu',str((U/'denoise/parent_gpu/execute.py').relative_to(ROOT))]
    else:
        group,a,b=steps[label]
        make(bundle,group)
        command=[sys.executable,'-Bu',str((Z/'execute.py').relative_to(ROOT)),
                 'fit' if group=='hardware' else group,'cuda',','.join(map(str,range(a,b))),'results.zip']
    with zipfile.ZipFile(bundle) as f:f.extractall(folder)
    start=time.perf_counter()
    with (run/'progress.log').open('x') as log:
        subprocess.run(command,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    results=folder/'results.zip'
    if label=='parent':packet_parent.receive(results)
    else:receive(results,group)
    (K/'logs').mkdir(exist_ok=True,parents=True)
    shutil.copyfile(run/'progress.log',K/'logs'/(label+'.log'))
    print(label,'measured process wall',time.perf_counter()-start,'s')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label',choices=[*steps,'parent'])
    p.add_argument('staging',type=Path)
    a=p.parse_args()
    launch(a.label,a.staging.resolve())
