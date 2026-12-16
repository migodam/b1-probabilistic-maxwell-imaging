"""B1: linear readout from saved open ports. No Maxwell solve or code search."""
from b_inputs import *

ACTIVE=np.array([1,4,7,10])
HIDDEN=np.setdiff1d(np.arange(12),ACTIVE)
S,T=np.triu_indices(12)
A,B=np.triu_indices(4)
OFF=S!=T
CODES=np.indices((3,)*8,dtype=np.int8).reshape(8,-1).T.copy()
def code(c):
    return ''.join(str(i) for i in c)
def asreal(z):
    return np.vstack((z.real,z.imag))
def cmdhash(c,w):
    return (digest(np.ascontiguousarray(c,dtype='u1').tobytes()),
            digest(np.ascontiguousarray(w,dtype='<f8').tobytes()))
@lru_cache(maxsize=1)
def commands():
    locked=json.loads((OLD/'locked/designs.json').read_text())
    cc={}
    for row in csvrows(ABS/'data/schedule.csv'):
        key=row['plan'],row['layout'],int(round(float(row['GHz'])*1000))
        assert len(row['code'])==8
        cc.setdefault(key,[]).append((list(map(int,row['code'])),float(row['dwell'])))
    plans={}
    for s,g in product(SOLVERS,FAMILIES):
        p=planid(g,s)
        if g in FAMILIES[2:]:
            js=json.loads((RAW/'plans'/(p+'.json')).read_text())
            assert js['complete'] and s in js['solvers']
        for n,f in product(LAYOUTS,TONES):
            if g in FAMILIES[:2]:
                row=locked[n][g][str(f/1000)]
                assert not np.any(row['route'])
                c,w=np.array(row['codes']),np.array(row['weights'])
            else:
                c,w=map(np.array,zip(*cc[p,n,f]))
                row=js['series'][f'{f/1000:.2f}'][n]
                assert np.array_equal(c,CODES[row['indices']])
                assert np.array_equal(w,row['weights'])
            assert c.shape==(20,8) and np.all((c>=0)&(c<=2)) and len(np.unique(c,axis=0))==20
            assert abs(w.sum()-20)<1.e-9 and w.min()>=.035-1.e-10
            if g=='limit4':assert max(w)<=4+1.e-9
            plans[s,g,n,f]=c,w
    for n,f,g in product(LAYOUTS,TONES,['original','plan','shared','limit4']):
        (c,w),(c2,w2)=(plans[s,g,n,f] for s in SOLVERS)
        assert np.array_equal(c,c2)
        if g in FAMILIES[:2]:assert np.array_equal(w,w2)
    return plans

def planhash(s,g,n):
    c,w=map(np.stack,zip(*(commands()[s,g,n,t] for t in TONES)))
    return cmdhash(c,w)

@lru_cache(maxsize=1)
def targets():
    source=json.loads((SRC/'data/frozen_layout.json').read_text())
    return {f:np.array(source['targets'][str(f/1000)]['point']) for f in TONES}

@lru_cache(maxsize=16)
def field(s,n,f):
    y=load(em(s,n,f))
    if s=='RWG':
        y['dg']=load(dg(n,f,'empty'))['dg']
        y['dg8']=load(dg(n,f,'sphere'))['dg']
    for sub in ('','8'):
        assert y['dz'+sub].shape==(512,12,12) and y['dg'+sub].shape==(48,12,12)
    for key in ('z','z8','z16','dz','dz8','dg','dg8'):
        assert np.isfinite(y[key]).all() and relative(y[key].swapaxes(-2,-1),y[key])<2e-8
    return y
def grid_check():
    # Same centroid order for the RWG cell and the edge-FEM's tetrahedra-to-cell scatter.
    xyz=(np.indices((8,8,8)).reshape(3,-1).T-3.5)*.03
    ix=np.floor(xyz/.03+4).astype(int)@np.array([64,8,1])
    assert np.array_equal(ix,np.arange(512))
    offsets=(np.indices((7,7,7)).reshape(3,-1).T-3)*.03/7
    sphere=np.mean(la.norm(xyz[:,None]+offsets,axis=2)<=.075,axis=1)*1.5
    assert np.array_equal(sphere.reshape(64,8),sphere.reshape(64,8)[:,::-1])
    np.savez(OUT/'grid.npz',xyz=xyz,sphere=sphere,amp=AMP,sigma=SIG,tones=TONES)
    axes=[]
    for f in TONES:
        z=field('RWG','S2',f)['dz8']
        y=field('P7','S2',f)['dz8']
        # Diagnostic, never a fitted permutation.
        scores=[]
        from itertools import permutations
        for order in permutations(range(3)):
            table=np.arange(512).reshape(8,8,8).transpose(order)
            for flip in product([1,-1],repeat=3):
                p=table[::flip[0],::flip[1],::flip[2]].ravel()
                scores.append(relative(y[p],z))
        axes.append(dict(MHz=f,identity=scores[0],best_other=min(scores[1:]),
                         S1_RWG_mirror_error=mirror(field('RWG','S1',f)['dz8']),
                         S1_P7_mirror_error=mirror(field('P7','S1',f)['dz8'])))
        assert scores[0]<min(scores[1:])
    write('coordinates',axes)
def mirror(v):
    x=v.reshape(64,8,-1)
    return relative(x,x[:,::-1])

def loads(f,c):
    ghz=f/1000.
    x=2*np.pi*ghz*np.array([4.7,8.2,10.])/(1.-(ghz/np.array([12.7,8.3,7.4]))**2)
    components=1.5+x/50+1j*x
    index=2 if f<=3010 else (1 if f<3400 else 0)
    bank=np.full((len(c),12),index)
    bank[:,HIDDEN]=c
    z=components[bank]
    z[:,ACTIVE]+=50
    return z,bank,components

def port(z,ld):
    j=(2*np.sqrt(50.))*np.linalg.solve(z[None]+np.eye(12)*ld[:,:,None],np.eye(12)[:,ACTIVE][None])
    return np.eye(4)-np.sqrt(50.)*j[:,ACTIVE],j

def powers(y,f,c):
    ld,bank,branches=loads(f,c)
    nul=np.full(12,50+1j*ld[0,ACTIVE[0]].imag)
    nul[ACTIVE]=ld[0,ACTIVE]
    b=-100*la.inv(y['z']+np.diag(nul))[np.ix_(ACTIVE,HIDDEN)]
    r=branches[c]-1j*nul[0].imag
    first=(b[None]*((r-50)/(r+50))[:,None,:])@b.T
    shift=port(y['z16'],ld)[0]-port(y['z'],ld)[0]
    return np.column_stack([np.mean(abs(first)**2,axis=(1,2)),np.mean(abs(shift[:,A,B])**2,axis=1)])

def W(y,bg):
    return .5*AMP/SIG*y['dz8' if bg=='sphere' else 'dz'][:,S,T].T
def bilinear(j):
    # Upper triangle of I^T dZ I. Both transposes here are unconjugated.
    x=np.swapaxes(j[:,:,A],1,2)
    y=np.swapaxes(j[:,:,B],1,2)
    m=x[:,:,S]*y[:,:,T]
    m[:,:,OFF]+=x[:,:,T[OFF]]*y[:,:,S[OFF]]
    return m
def act(y,f,c,bg):
    ld,bank,branches=loads(f,c)
    s0,j0=port(y['z'],ld)
    m0=bilinear(j0)
    if bg=='empty':return m0
    s,j=port(y['z8'],ld)
    m=bilinear(j)
    geom=.5*(m@y['dg8'][:,S,T].T-m0@y['dg'][:,S,T].T)
    du=.5*(j[:,:,A]*j[:,:,B]-j0[:,:,A]*j0[:,:,B]).swapaxes(1,2)
    esr=du*.1*branches.real[bank][:,None,:]
    # One electrical degree. Active branches use the reference-plane term instead.
    dl=1j*np.pi/180*(ld**2-2500)/100
    dl[:,ACTIVE]=0
    pair=np.eye(12)[ACTIVE[A]]+np.eye(12)[ACTIVE[B]]
    ph=du*dl[:,None]+1j*np.pi/180*(s-s0)[:,A,B,None]*pair[None]
    el=(np.stack([esr,ph],axis=-1)[:,:,:,None,:]*np.eye(3)[bank][:,None,:,:,None]).reshape(len(c),10,72)
    return np.concatenate([m,geom/SIG,el/SIG],axis=2)

def fixed(s,g,n):
    pieces=[[],[],[]]
    for f in TONES:
        c,w=commands()[s,g,n,f]
        y=field(s,n,f)
        for i,bg in enumerate(('empty','sphere')):
            m=act(y,f,c,bg)*np.sqrt(w)[:,None,None]
            pieces[i].append(m[:,:,:78].reshape(-1,78)@W(y,bg))
            if i:pieces[2].append(m[:,:,78:].reshape(-1,120))
    return tuple(asreal(np.vstack(x)) for x in pieces)
