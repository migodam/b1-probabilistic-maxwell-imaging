"""Build empty fixtures and lock operating points without target labels."""
from engine import *
from scipy.optimize import brentq

def key(name,variant): return SCR/(name+'_'+variant+'.npz')
def store(name,variant,model):
    np.savez(key(name,variant),z=model[0],e=model[1],g=model[2])
def get(name,variant):
    with np.load(key(name,variant)) as a:return a['z'],a['e'],a['g']
def oper(d):return (d['active'],d['tune'],d['off'])
def info(name,d,tag,z,e):
    p=oper(d)
    s,i=network(z,*p)
    v=spectrum(jac(hfields(e,i)))
    return dict(arm=name,grid=tag,off=d['off'],echo=echo(z,*p),**metrics(v),
                wave_max=max(la.svdvals(t)[0] for t in s),Smax=la.svdvals(all_s(z,d['tune']))[0])
def main():
    SCR.mkdir(exist_ok=True,parents=True)
    des=json.loads((OUT/'selection.json').read_text())['designs']
    des['tight']=dict(des['mixed'],g=dict(des['mixed']['g'],closed=False))
    rows=[];cost=[]
    for name,d in list(des.items()):
        for tag,nw,ns,w in [('rough',6,10,1),('main',8,14,2)]:
            t=time.perf_counter();c=time.process_time()
            ch=Chamber(d['g'],nw,ns,w)
            for n in ([5,6] if tag=='main' else [5]):
                model=ch.fields(n,True)
                z,e,g=model
                gridname=tag if n==5 else 'ref'
                store(name,gridname,model)
                result=info(name,d,gridname,z,e)
                rows.append(result)
                print(result,flush=True)
                if n==5 and tag=='main':
                    if name=='closed':target=result['echo']
                    if name=='mixed' and abs(target-result['echo'])>.30:
                        def f(x):return echo(z,d['active'],d['tune'],x)-target
                        candidates=[brentq(f,i,i+1) for i in range(-150,150) if f(i)*f(i+1)<=0]
                        delta=min(candidates,key=lambda x:abs(x-d['off'])) if candidates else min(range(-150,151),key=lambda i:abs(f(i)))
                        des['trim']=dict(d,off=delta)
                    if not d['g']['closed']:store(name,'pt',point(d['g'],5,14,2))
                if name=='mixed' and 'trim' in des:rows.append(info('trim',des['trim'],gridname,z,e))
            cost.append(dict(arm=name,metal=tag,edges=len(ch.z),surface_MiB=ch.z.nbytes/2**20,
                        G_MiB=g.nbytes/2**20,z_sym=ch.sym,port_sym=rel(z,z.T),G_sym=rel(g,g.T),
                        assembly_LU=ch.cost,wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c,peak_MiB=rss()))
    dump(OUT/'fixtures.json',des)
    table(OUT/'fixtures.csv',rows);table(OUT/'setup.csv',cost)
if __name__=='__main__':main()
