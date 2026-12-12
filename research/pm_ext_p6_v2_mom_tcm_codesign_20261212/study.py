"""Geometries, cached empty solvers, and calibration-only training specimens."""
from design import *
def designs():
    # inactive feed centres and directions shared. Deflect active strips only.
    return dict(
     original=array_geo(),
     parallel=array_geo(r=.17),
     normal=array_geo(r=.15,z=[.032,.025,-.017,-.029]),
     kite=array_geo(r=[.152,.208,.185,.154],tilt=[0,32,-25,8],z=[.019,-.016,-.023,.012]),
     axial=array_geo(r=[.156,.172,.156,.172],tilt=[30,0,-30,0],z=[.025,-.028,.022,-.015]),
     cross=array_geo(r=.172,tilt=[90,0,90,0],z=[.028,-.022,-.032,.012]),
     slant=array_geo(r=.166,tilt=[40,35,-40,-35],z=[.012,.035,-.011,-.035]),
     fan=array_geo(r=[.16,.238,.153,.238],tilt=[50,0,-34,0],z=[.035,0,-.03,0]),
     fork=array_geo(r=[.147,.228,.193,.226],tilt=[0,0,35,0],z=[.022,.014,-.025,-.016]),
     wing=array_geo(r=[.154,.229,.234,.15],tilt=[30,0,0,-42],z=[.03,0,0,-.034]),
     zig=array_geo(r=[.144,.238,.146,.238],z=[.04,0,-.04,0]),
     split=array_geo(r=[.14,.22,.14,.22],tilt=[62,0,-62,0],z=[.026,0,-.024,0]),
     vane=array_geo(r=[.208,.197,.19,.203],tilt=[-17,25,31,-25],z=[-.028,.017,.033,-.022]),
     fin=array_geo(r=[.238,.146,.238,.15],tilt=[0,46,0,39],z=[0,.032,0,-.031]),
     edge=array_geo(r=[.161,.228,.138,.183],tilt=[33,0,0,-32],z=[.04,0,-.022,-.04],u=[-.03,0,.042,.024]))
def path(name,f,level,n):
    return SCR/f'cache/{name}/{level}_{f:.4f}_{n}.npz'
def save(name,f,level,ns,g,report=False):
    start=clock()
    mks=[n for n in ns if not path(name,f,level,n).is_file()]
    if not mks:return
    a=Box(g,f,level)
    for n in mks:
        dest=path(name,f,level,n)
        dest.parent.mkdir(exist_ok=True,parents=True)
        z,e,G=a.fields(n,True)
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,z=z,e=e,G=G,q=a.q,g=json.dumps(g))
        os.replace(tmp,dest)
        if report:
            rec=dict(name=name,f=f,level=level,n=n,edges=len(a.z),Z=rel(a.z,a.z.T),z=rel(z,z.T),G=rel(G,G.T),
                 minR=la.eigvalsh(z.real)[0],smax=la.svdvals(matched(z,f)[0])[0],**runtime(start))
            dump(dest.with_suffix('.json'),rec)
            print(name,f,level,n,len(a.z),round(rec['sec'],2),rec['smax'],flush=True)
def get(name,f,level,n,g=None):
    if g is None:g=designs()[name]
    save(name,f,level,[n],g,True)
    with np.load(path(name,f,level,n)) as a:
        assert json.loads(str(a['g']))==g
        return a['z'],a['e'],a['G'],complex(a['q'])
def view(cfg,f):
    return cfg.get('views',{}).get(str(f),cfg.get('base',cfg['name']))
def orientation(cfg,f):
    return int(cfg.get('rot',{}).get(str(f),0))
def turn(n,axis):
    # Indices in chamber order of the corresponding cells in laboratory coordinates.
    order=np.arange(n**3).reshape(n,n,n)
    if axis:order=np.rot90(order,1 if axis>0 else -1,axes=(abs(axis)-1,2))
    return order.ravel()
def rotated(m,axis):
    if not axis:return m
    z,e,G,q=m
    n=round((len(e)//3)**(1/3))
    order=turn(n,axis)
    inv=(np.argsort(order)[:,None]*3+np.arange(3)).ravel()
    return z,e[inv],G[np.ix_(inv,inv)],q
def load(cfg,n,fs=freqs,level='main'):
    return [rotated(get(view(cfg,f),f,level,n,None if 'views' in cfg else cfg['g']),orientation(cfg,f)) for f in fs]
def cache_stats():
    r=[json.loads(p.read_text()) for p in sorted((SCR/'cache').rglob('*.json'))]
    table(DATA/'mesh.csv',r)
if __name__=='__main__':
    for name,g in designs().items():
        if clearance(g)<=.0001:print('skip',name,clearance(g));continue
        for f in freqs:save(name,f,'main',[5,6],g,True)
    cache_stats()
