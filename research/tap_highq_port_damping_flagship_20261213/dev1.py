"""Test whether finer fields and different common TV remedy the observed bias."""
from develop import *
def runs(name,prob,plan):
    for label,opt in plan.items():
        tr,s=trial(prob,**opt)
        tr.save(ROOT/name/(label+'.npz'))
        save_csv(ROOT/name/(label+'.csv'),s)
    bundle(name)
if __name__=='__main__':
    runs('dev1',problem(),{'Port%d'%j:dict(method='Port',tv=w,steps=16) for j,w in enumerate([.0003,.00005,.00001,.000001,.009])} |
        {'Split':dict(method='Split',tv=.0003,soft=80,steps=15),'Full':dict(method='Both',tv=.0003,weight='all',steps=14)})
    runs('dev1b',problem(n=8),{'Port':dict(method='Port',tv=.0003,steps=10),'Split':dict(method='Split',tv=.00005,steps=11)})
