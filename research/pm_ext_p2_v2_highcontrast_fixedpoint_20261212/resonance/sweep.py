"""A stronger prior-only baseline. No auxiliary imaging, no geometry label."""
from surface import *
from caps import Clipped
def prototypes(tag):
    z,lo,hi=init(tag,np.full(6**3,.025),6)
    for axis in (range(3) if tag=='pair' else [0]):
        for a in (1.,3.,5.,7.,9.,11.):
            if tag=='bored':
                u=np.r_[np.zeros(3),[.386]*3,np.zeros(3),[.234]*3,np.zeros(5),.122,a]
            if tag=='layers':
                u=np.r_[np.zeros(3),.425,.376,.405,np.zeros(6),.218,.194,.216,np.zeros(3),.625*a,a]
            if tag=='pair':
                e=np.eye(3)[axis]
                u=np.r_[-.18*e,.22,.247*e,.16,a]
            assert len(z)==len(u) and violation(tag,u).max()<1e-12
            yield u,lo,hi
def sweep(op,packet,dest,budget,assembly,method):
    t=Timed(op,packet,dest,budget,assembly)
    t.track()
    ft=Clipped(op,32)
    rows=[]
    try:
        t.phy.start(H0,0.,6)
        entries=[]
        for tag in ('pair','layers','bored'):
            trial=[]
            for z,lo,hi in prototypes(tag):
                v=ft.matrix(tag,z)[0]
                value=t.phy.calc(v)[0]
                t.log(v,value,np.nan,1,z,48,tag)
                e=t.rows[-1]['train']
                trial.append((e,tag,z.copy(),lo,hi))
            e,tag,z,lo,hi=min(trial,key=lambda a:a[0])
            entries.append((e,tag,z,lo,hi))
            rows.append(dict(tag=tag,relative=e,seed=json.dumps(z.tolist())))
        for entry in sorted(entries,key=lambda a:a[0]):
            optimize(t,ft,entry,method)
    except TimeoutError:t.rows[-1]['reason']='timeout'
    save_csv(dest.with_suffix('.seeds.csv'),rows)
    t.finish(render)
if __name__=='__main__':
    for tag in ('pair','layers','bored'):print(tag,len(list(prototypes(tag))))

