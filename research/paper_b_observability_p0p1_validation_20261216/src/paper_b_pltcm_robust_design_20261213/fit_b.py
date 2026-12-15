"""The fitting process opens only the nominal hardware and y. No scoring module."""
from common_b import *
from multiprocessing import get_context
def fitpath(name,key,j,l=48):
    return OUT/('fits' if l==48 else 'continuations')/key/name/f'{j+1:02d}.npz'
def loady(name,key,j):
    src=OUT/'legal'/key
    if key in ('new','confirm'):return np.load(src/(name+'.npz'))['y'][j]
    return np.load(src/name/f'{j+1:02d}.npz')['y'][0]
def fit_batch(item):
    name,key=item
    st=d.clock()
    plan=getplan(name)
    cfg=[config(plan,f) for f in h.FS]
    todo=[]
    for j in range(8):
        try:y=loady(name,key,j)
        except FileNotFoundError:continue
        if not fitpath(name,key,j).exists() or (str(np.load(fitpath(name,key,j))['stop'])=='limit' and not fitpath(name,key,j,144).exists()):todo.append((j,y))
    if not todo:return
    models=[assembled(name,f) for f in h.FS];pre=d.runtime(st)
    for j,y in todo:
        for limit in (48,144):
            dest=fitpath(name,key,j,limit)
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True);start=d.clock()
                pr=v.Raw(models,cfg,dict(y=y[None]),0,'empty',name)
                a=v.solve(pr,'primary',limit)
                safe(dest,**a,**d.runtime(start),setup=pre['sec'],setup_cpu=pre['cpu'],limit=limit)
                print(key,name,j+1,limit,a['stop'],len(a['hist']),round(d.runtime(start)['sec'],2),flush=True)
                pre=dict(sec=0.,cpu=0.)
            if str(np.load(dest)['stop'])!='limit':break
def available():
    for k in (OUT/'legal').glob('*'):
        if not k.is_dir():continue
        for item in sorted(k.iterdir()):
            if item.is_dir() or (item.suffix=='.npz' and (item.stem in gs() or item.stem=='B031')):yield item.stem,k.name
if __name__=='__main__':
    jobs=list(available())
    if len(sys.argv)>2:jobs=[q for q in jobs if q[1] in sys.argv[2:]]
    with get_context('spawn').Pool(int(sys.argv[1])) as worker:worker.map(fit_batch,jobs,chunksize=1)
