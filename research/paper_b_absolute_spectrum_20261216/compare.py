"""Matched finite-difference effects at the original commands. Never rescale the fields."""
from core import *
STORE=WORK/'metrics';STORE.mkdir(exist_ok=True)
def flat(y):return np.asarray(y).reshape(-1)
def splitz(z):
    a=np.diag(np.diag(z))
    return a,z-a
def loadcase(q,n,f,bg):
    code,w=codes(n,f);l,ix=h.states(f,h.CODES[code])
    g='8' if bg else ''
    z=q['z'+g];dz=q['dz'+g]
    s,i=h.drive(z,l,ix)
    s0,i0=h.drive(q['z'],l,ix)
    a=z[None]+l[:,:,None]*np.eye(12)
    ss=np.linalg.svd(a,compute_uv=False)
    d1,d2=splitz(z)
    return dict(z=z,diag=d1,mutual=d2,loss=z.real,X=z.imag,dz=dz,port=h.read(z,f),active=s,
                minus=s-s0,delta=z-q['z'],current=i,loaded=a,sv=ss,
                J=deriv(dz,i,w))
def deriv(dz,i,w):
    return jac(dz,i)*(AMP/h.SIG)*np.repeat(np.sqrt(w),10)[:,None]
def stack(cases,g):
    return np.concatenate([c[g] for c in cases],axis=0)
def getraw(t,n,bg):
    return [loadcase(get(t,n,f),n,f,bg) for f in FOUR]
def tasks(job):
    t,n,bg=job
    key=STORE/f'{t}_{n}_{bg}.npz'
    if key.exists():return
    start=d.clock();raw=getraw(t,n,bg);full=stack(raw,'J')
    rows=[];spectra=[];odds=[]
    for ix,y in enumerate([r['J'] for r in raw]+[full]):
        m,s,o=curves(d.real(y));spectra.append(np.pad(s,(0,512-len(s))))
        odds.append(np.pad(o,(0,256-len(o))))
        sel=raw if ix==4 else raw[ix:ix+1]
        sv=stack(sel,'sv')
        rows.append(dict(solver=t,layout=n,background='sphere' if bg else 'empty',
                    GHz=0 if ix==4 else FOUR[ix],**m,
                    min_loaded=sv[:,-1].min(),cond_max=np.max(sv[:,0]/sv[:,-1]),
                    current=la.norm(stack(sel,'current')),dz=la.norm(stack(sel,'dz')),
                    self_X=np.mean(np.diagonal(np.array([e['z'] for e in sel]),axis1=-2,axis2=-1).imag),
                    X_sd=np.std(np.diagonal(np.array([e['z'] for e in sel]),axis1=-2,axis2=-1).imag)))
    safe(key,total=spectra,odd=odds,rows=json.dumps(rows),**d.runtime(start))
    return t,n,bg,m['rank'],round(m['norm'],2)
@lru_cache(40)
def info(t,n,bg):return load(STORE/f'{t}_{n}_{bg}.npz')
def effects(job):
    t,r,n,bg=job
    xx=getraw(t,n,bg);yy=getraw(r,n,bg)
    data=[];summ=[];err=0.
    for x,y,f in zip(xx,yy,FOUR):
        w=codes(n,f)[1]
        # Exact two-factor decomposition of the change in I^T Z' I (both orders).
        z=deriv(y['dz'],x['current'],w);u=deriv(x['dz'],y['current'],w)
        inc1=(z-y['J']+x['J']-u)*.5
        inc2=(u-y['J']+x['J']-z)*.5
        ds=.5*y['current'].swapaxes(-2,-1)@(x['z']-y['z'])@x['current']
        err=max(err,la.norm(ds-(x['active']-y['active'])),la.norm(x['J']-y['J']-inc1-inc2)/la.norm(y['J']))
        data.append((inc1,inc2))
    assert err<1e-7,err
    for k,f in enumerate([*FOUR,0]):
        sl=slice(None) if k==4 else slice(k,k+1)
        a,b=xx[sl],yy[sl]
        def diff(g):return rel(stack(a,g),stack(b,g))
        def spe(g):return rel(info(t,n,bg)[g][k],info(r,n,bg)[g][k])
        J=stack(a,'J')-stack(b,'J')
        G=stack(b,'J')
        E,H=(np.vstack(z) for z in zip(*data[sl]))
        def share(J,X):return np.vdot(J,X).real/max(la.norm(J)**2,1e-30)
        J2=la.norm(J)**2;den=la.norm(stack(xx,'J')-stack(yy,'J'))**2
        summ.append(dict(solver=t,reference=r,layout=n,background='sphere' if bg else 'empty',GHz=f,
             **{m:diff(m) for m in ['z','diag','mutual','loss','X','dz','port','active','current','J']},
             minus=diff('minus') if bg else '',delta=diff('delta') if bg else '',
             total=spe('total'),odd=spe('odd') if n=='S2' else '',
             J_load=la.norm(E)/la.norm(G),J_open=la.norm(H)/la.norm(G),load_share=share(J,E),
             J_square_share=J2/max(den,1e-30),identity=err))
    return summ
INT=['RWG','Match','Mpec','Mgap','Mquad','Mstrip','Mwall','Rgap','Rpec','Rquad','Wall6','Wall10','Wall12','W10pec','Strip10','Strip18','Strip22']
FEM=[s+t for s in ['D','F','W'] for t in ['2','2r','3']]
def run(extra):
    tags=[t for t in dict.fromkeys([*INT,*BASES,*FEM,*extra]) if has(t)]
    pairs=[(t,'RWG') for t in tags if t!='RWG']+[(t,'Match') for t in tags if t not in ['RWG','Match']]
    pairs+=[('Wall12','Wall10'),('Strip22','Strip18'),('W10pec','Wall10'),('C2r','C2'),('L2r','L2p'),('L2p','L2'),('L4','L2r'),('C3','Strip18'),('C1','Strip10')]
    pairs+=[(f'{s}{l}',f'{r}{l}') for s,r in [('C','L'),('D','L'),('D','C'),('F','D'),('W','D')] for l in ['2','2r','3']]
    pairs+=[(t+lvl,r) for t,r in zip(['W','F'],['Mpec','Mgap']) for lvl in ['2','2r']]
    pairs+=[(t+'2r',t+'2') for t in 'DFW']+[('D3','Strip18')]
    pairs+=[(a,b) for a,b in [('D2r','Wall12'),('W2r','W10pec'),('D2','Wall12')]]
    for l in ['2','5','6','7']:
        pairs+=[('A'+l,'D'+l),('A'+l,'V16'),('D'+l,'VM16'),('D'+l,'Wall12')]
    for t in ['D','A']:
        pairs+=[(t+'6',t+'5'),(t+'7',t+'6'),(t+'7',t+'2'),(t+'5',t+'2')]
    pairs+=[('A5','C2r'),('D4','D2'),('D5','D4'),('W2r','Mpec'),('F2r','Mgap')]
    for l in ['6','7']:
        pairs+=[('P'+l,'A'+l),('P'+l,'V16')]
    pairs+=[('P7','P6'),('A7','C2r'),('A7','L2r')]
    pairs+=[tuple(k.split('/')) for k in os.getenv('PB_PAIRS','').split(',') if '/' in k]
    pairs=[(t,r) for t,r in dict.fromkeys(pairs) if t in tags and r in tags and r!=t]
    jobs=list(product(tags,ARP,[0,1]))
    workers=int(os.getenv('PB_CPUS','2'))
    pool(tasks,jobs,workers)
    rows=[];sp=[]
    for t,n,bg in jobs:
        dat=info(t,n,bg)
        rows+=json.loads(str(dat['rows']))
        for mode in ['total','odd']:
            for i,vv in enumerate(dat[mode][-1]):
                sp.append(dict(solver=t,layout=n,background='sphere' if bg else 'empty',mode=mode,index=i+1,sigma=vv))
    record('metrics.csv',rows);record('spectra.csv',sp)
    todo=[(t,r,n,bg) for (t,r),(n,bg) in product(pairs,product(ARP,[0,1]))]
    with get_context('spawn').Pool(workers) as p:
        out=p.map(effects,todo)
    record('effects.csv',[row for part in out for row in part])
    for entry in out:
        a=entry[-1]
        if a['layout']=='S2' and a['background']=='sphere':
            print(a['solver'],a['reference'],*[round(a[k]*100,3) for k in ['port','active','minus','dz','J','total','odd','load_share']])
if __name__=='__main__':run(sys.argv[1:])
