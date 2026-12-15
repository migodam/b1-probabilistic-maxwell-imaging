"""Local information with 120 instrumental directions and finite stress designs."""
from common_b import *
from fast import FastBox
import instrument as ins
sys.path.insert(0,str(HERE/'projection'))
import tangent as tang
from multiprocessing import get_context

def hook(name):
    plan=read(OUT/'high'/name/'plan.json')
    h.plan=lambda key,f:tuple(np.asarray(plan[str(f)][k]) for k in ('codes','route','weights'))
def draw(seed,mm=.30,scenario='joint'):
    rng=np.random.default_rng(seed)
    moves=rng.uniform(-1,1,(12,4));moves[:,:3]*=mm/.30
    electric=rng.uniform(-1,1,(12,3,2))
    if scenario=='place':moves[:,3]=0;electric*=0
    if scenario=='tilt':electric*=0
    if scenario=='components':moves*=0
    return moves,electric
def probe(g,name,f,theta,x):
    # Evaluate the same calibrated information problem on a rebuilt device.
    moves,e=theta
    alt=tang.perturb(g,moves)
    c=tang.full_circuit(name,f,e)
    b=FastBox(alt,f);a=(*b.fields(8,True),b.q)
    del b
    z,E,err=v.wave(a,x)
    j=h.drive(z,*c[:2])[1]*c[-1][:,None,:]
    A=d.jac(E,j,a[-1])*np.repeat(np.sqrt(c[2]),10)[:,None]/h.SIG
    return d.real(A),err
def deriv(g,name,f,x):
    # Evaluate the 48 reciprocal derivatives one strip at a time. Nothing dense
    # with shape (n_geom, n_edge, n_edge) is stored.
    b=FastBox(g,f)
    a,r=tang.init(b)
    z,ec,res=v.wave(a,x)
    pol=b.q*np.repeat(x,3)[:,None]*ec
    j0=b.j;j1=j0+r@pol
    cat=np.hstack((j0,j1))
    W=np.empty((2,48,12,12),complex)
    for port in range(12):
        for m,(i,L,F) in enumerate(tang.one_strip(b,port)):
            s=slice(i,i+len(L))
            t=L@cat
            W[0,port*4+m]=j0[s].T@t[:,:12]
            W[1,port*4+m]=j1[s].T@(t[:,12:]-F.T@pol)
    W+=W.transpose(0,1,3,2)
    old=tang.scatter
    try:
        tang.scatter=lambda *args:(z,ec,W)
        A,B=tang.tangent(name,f,a,x)
    finally:tang.scatter=old
    return A,B,res
def met(A):
    eig=la.eigvalsh(A.T@A*5.12)
    return dict(D=float(np.log1p(eig.clip(0)).sum()),rank=int(sum(eig>=1)),E=float(la.svdvals(A@basis(8))[-1]*np.sqrt(5.12)))
def robust(name):
    dest=OUT/'robust'/f'{name}.json'
    if dest.exists():return read(dest)
    t=d.clock();g=gs()[name];hook(name);x=d.ball(8)
    A=[];B=[];errors=[]
    for f in h.FS:
        a,b,r=deriv(g,name,f,x)
        A.append(a);B.append(b);errors.append(r)
    A=d.real(np.vstack(A));B=d.real(np.vstack(B))
    u,s,vt=la.svd(B,full_matrices=False)
    row=dict(id=name,nuis=int(np.sum(s>s[0]*1e-6)))
    noprior=np.flatnonzero(s>s[0]*1e-6)
    # Profile, marginal precision square root, nominal
    for prefix,H in [('nom',A),('hard',A-u[:,noprior]@(u[:,noprior].T@A)),('soft',A-(u*(1-1/np.sqrt(1+s*s/3)))@(u.T@A))]:
        row.update({prefix+'_'+k:v0 for k,v0 in met(H).items()})
        row[prefix+'_keep']=la.norm(H)**2/la.norm(A)**2
    delta=abs(row['nom_D']-read(OUT/'high'/name/'metrics.json')['D'])
    assert delta<1e-5,delta
    # Ridge displacement induced by uniform assembly uncertainty at a known sphere.
    G=A.T@A
    R=la.solve(G+np.eye(len(G))/5.12,A.T@B,assume_a='pos')
    row.update(bias=la.norm(R)/np.sqrt(3*512),delta=delta,tangent_sec=d.runtime(t)['sec'])
    safe(dest.with_suffix('.npz'),s=s,AtA=A.T@A,AtB=A.T@B,BtB=B.T@B)
    for j in range(3):
        test=[];theta=draw(326150+j)
        for f in h.FS:
            a,r=probe(g,name,f,theta,x)
            test.append(a);errors.append(r)
        m=met(np.vstack(test))
        row.update({f'stress{j}_'+k:v0 for k,v0 in m.items()})
    for k in ('D','E','rank'):
        row['worst_'+k]=min([row['nom_'+k]]+[row[f'stress{i}_'+k] for i in range(3)])
    row.update(res=max(errors),**d.runtime(t))
    d.dump(dest,row);print(name,row['nom_rank'],row['hard_rank'],row['soft_rank'],round(row['sec'],1),flush=True)
    return row
def finalize():
    pick=read(OUT/'picks.json')
    names=[r['id'] for r in csvread(OUT/'balanced.csv')]
    rows=[read(OUT/'robust'/f'{n}.json') for n in names]
    d.table(OUT/'robust.csv',rows)
    for k in ('worst_E','worst_D','hard_D','soft_D'):
        pick[k]=max(rows,key=lambda r:r[k])['id']
    selected={k:pick[k] for k in ['S1','S2','R','D','PL3','PL4','worst_E','hard_D','soft_D']}
    d.dump(OUT/'stress_picks.json',selected);print('STRESS',selected,flush=True)
if __name__=='__main__':
    (OUT/'robust').mkdir(exist_ok=True)
    tang.lib()
    names=sys.argv[2:] or [r['id'] for r in csvread(OUT/'balanced.csv')]
    with get_context('spawn').Pool(int(sys.argv[1])) as w:w.map(robust,names,chunksize=1)
    if not sys.argv[2:]:finalize()
