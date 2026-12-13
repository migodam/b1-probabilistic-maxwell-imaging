import design as d
from design import np,la
def path(name,f,n=8,level='main'):
    return d.SCR/'models'/f'{name}_{level}_{round(f*1000)}_{n}.npz'
def model(name,f,n=8,level='main',g=None):
    dest=path(name,f,n,level)
    if not dest.exists():
        if g is None:g=d.array_geo() if name=='S1' else d.json.loads((d.DATA/'geometry.json').read_text())[name]
        start=d.clock()
        a=d.Box(g,f,level)
        z,e,G=a.fields(n,True)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(f'.{d.os.getpid()}.npz')
        np.savez(tmp,z=z,e=e,G=G,q=a.q,g=d.json.dumps(g))
        d.os.replace(tmp,dest)
        cost=dict(name=name,f=f,n=n,level=level,dof=len(a.z),recip=d.rel(a.z,a.z.T),Rmin=la.eigvalsh(z.real)[0],Gerr=d.rel(G,G.T),**d.runtime(start))
        d.dump(dest.with_suffix('.json'),cost);print(cost,flush=True)
        return z,e,G,a.q
    with np.load(dest) as a:
        if g is not None:assert d.json.loads(str(a['g']))==g
        return a['z'],a['e'],a['G'],complex(a['q'])
if __name__=='__main__':
    import sys
    name=sys.argv[1]
    for f in [3.,2.7,3.15,3.5,3.6]:
        z,e,G,q=model(name,f)
        print(name,f,np.round(np.diag(z),1),flush=True);del G
