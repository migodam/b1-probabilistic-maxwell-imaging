"""Numerical trace upper bounds using all switch states, never just the training codes."""
from spectra import *
from contextlib import contextmanager
from tempfile import TemporaryDirectory
def known_matrix(f,inp,codes):
    current=h.drive(inp['z'],*h.states(f,codes))[1]
    s,t=jb.S,jb.T
    a,b=jb.A,jb.B
    x=current[:,:,a].transpose(0,2,1);y=current[:,:,b].transpose(0,2,1)
    m=x[:,:,s]*y[:,:,t]
    m[:,:,s!=t]+=x[:,:,t[s!=t]]*y[:,:,s[s!=t]]
    return m
@contextmanager
def profiles(level,bg):
    previous=jb.catalog,jb.out,jb.load_terms
    with TemporaryDirectory(dir=WORK/'compute') as td:
        ops={};F=np.zeros((632,632))
        jb.out=STORE/f'{level}_{bg}_bound';jb.out.mkdir(exist_ok=True)
        for f in FOUR:
            inp=inputs(oned('S1',level,f),bg)
            path=Path(td)/(str(f)+'.npy')
            M=np.lib.format.open_memmap(path,mode='w+',dtype=complex,shape=(6561,10,198))
            cov=np.zeros((198,198),complex)
            for j in range(0,len(M),144):
                raw=jb.raw(f,inp,h.CODES[j:j+144])
                M[j:j+len(raw)]=raw
                mat=raw.reshape(-1,198)
                cov+=mat.conj().T@mat
            t=la.block_diag(inp['W'],np.eye(120))
            F+=h.K/len(M)*(t.conj().T@cov@t).real
            del M
            ops[f]=(np.load(path,mmap_mode='r'),inp)
        jb.catalog=lambda f:ops[f]
        jb.load_terms=lambda f:ops[f][1]
        try:yield (F+F.T)*.5,ops
        finally:
            jb.catalog,jb.out,jb.load_terms=previous
            ops.clear()
def score(W,M,U):
    # Factor the orthogonal tail, avoiding cancellation of large leading modes.
    R=W-(W@U)@U.T
    L=la.qr(R.conj().T,mode='r')[0][:len(W)].conj().T
    return np.concatenate([np.sum(abs(b@L)**2,axis=(1,2)) for b in np.array_split(M,22)])
def improve(F,ops,iters):
    avg=F[:512,:512].copy()
    D=np.zeros_like(avg);total=np.zeros((4,6561));den=0.
    best=float('inf');runs=[]
    for j in range(iters):
        eig,V=la.eigh(avg)
        R=V[:,eig>=1.]
        mix=np.stack([score(inp['W'],M[:,:,:78],R) for M,inp in ops.values()])
        D+=(j+1.)*(R@R.T);total+=(j+1.)*mix;den+=j+1.
        value=(np.trace(D)+h.K*total.max(1).sum())/den
        primal=np.minimum(eig,1.).sum()
        runs.append([j,len(R.T),primal,value])
        if value<best:
            pick=D/den;best=value
        nextMat=np.zeros_like(avg)
        for idx,(M,inp) in zip(mix.argmax(1),ops.values()):
            J=M[idx,:,:78]@inp['W'];nextMat+=h.K*(J.conj().T@J).real
        avg+=(nextMat-avg)/(j+6.)
    assert best>max(r[2] for r in runs)-1e-5
    return pick,runs
def mixedcheck(ops,D):
    # Keep the mixture strictly within the order interval at double precision.
    D=(D+1.e-10*np.eye(512))/(1+2.e-10)
    eig,U=la.eigh(D);assert eig[0]>=0 and eig[-1]<=1
    Q=(U*np.sqrt(1-eig))@U.T
    indices=[];maxima=[];gap=0.
    for f,(M,inp) in ops.items():
        W=inp['W']
        val=score(W@Q,M[:,:,:78],np.empty((512,0)))
        idx=int(val.argmax());indices.append(idx);maxima.append(val[idx])
        J=known_matrix(f,inp,h.CODES[idx:idx+1])[0]@W
        gap=max(gap,abs(la.norm(J@Q)**2-val[idx]))
    return np.trace(D)+20*sum(maxima),indices,maxima,gap
def one(level,bg,steps=96):
    path=STORE/f'{level}_{bg}_checks.json'
    if path.exists():return read(path)
    t=d.clock();rows=[];pfx=dict(solver=level,background=bg)
    def add(rule,kind,bound,cut,extra,codes,vals,err):
        assert err<1e-6 and abs(cut+extra+20*sum(vals)-bound)<1e-6
        row=dict(**pfx,assembly=rule,method=kind,states=26244,trace=cut,prior=extra,
                 bound=bound,cap=int(np.floor(bound+1e-6)),check=err,
                 **{'max_'+str(i):v for i,v in enumerate(vals,1)},
                 **{'arg_'+str(i):int(v) for i,v in enumerate(codes,1)})
        rows.append(row);print(level,bg,rule,kind,bound,err,flush=True)
    with profiles(level,bg) as (F,ops):
        for lam,rule in ([(-1,'known')] if bg=='empty' else [(-1,'known'),(0,'removed'),(3,'soft')]):
            out=jb.solve(F,lam)
            obj=np.load(jb.out/f'ridge_{lam}.npz')
            i=int(obj['bounds'].argmin());P=obj['P'];X=obj['X']
            cm=obj['maxat'][:,i];vm=obj['maxcost'][:,i]
            add(rule,'projector',out['bound'],out['cut'],out['extra'],cm,vm,out['check'])
        if bg=='empty':
            if level=='RWG':
                D=np.load(HOME/'locked/empty_mixture.npz')['D'];runs=[]
            else:D,runs=improve(F,ops,steps)
            bound,idx,maximum,gap=mixedcheck(ops,D)
            safe(jb.out/'mixture.npz',D=D,runs=runs)
            add('known','mixture',bound,(np.trace(D)+512e-10)/(1+2e-10),0.,idx,maximum,gap)
    for row in rows:row.update(d.runtime(t))
    d.dump(path,rows)
    return rows
def run(levels):
    rows=[]
    for lev in levels:
        for bg in ('empty','sphere'):
            rows+=one(lev,bg)
            record('bounds.csv',rows)
if __name__=='__main__':run(['RWG',*sys.argv[1:]])
