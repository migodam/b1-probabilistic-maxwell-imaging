"""Hardware/load and known-background sensitivity of the tail projector certificate."""
from ceiling import *
import model
from functools import lru_cache
@lru_cache(None)
def anchors(name,f,level,kind):
    arm='S2' if name=='S3' else name
    if level=='main' and kind=='air':
        return load(arm,f)
    p=model.path(arm,f,N,level)
    if not p.exists():model.model(arm,f,N,level)
    with np.load(p) as raw:
        z,e,q=raw['z'],raw['e'],complex(raw['q'])
        if kind in ['ball','uniform']:
            x=d.ball(N) if kind=='ball' else np.full(N**3,.45)
            z,e=d.material((z,e,raw['G'],q),x)
        elif kind!='air':raise ValueError(kind)
    return z,e,q
SPECS=[('main','air',30),('main','air',50),('main','air',80),('main','ball',50),
       ('fine','air',50),('main','uniform',50)]
def label(level,kind,Q):return '' if (level,kind,Q)==('main','air',50) else f'_{level}_{kind}_{Q}'
def bound(level,kind,Q,force=False):
    def loader(name,f):return anchors(name,f,level,kind)
    suffix=label(level,kind,Q)
    path=DATA/f'S1{suffix}_ceiling.json'
    if path.exists() and not force:return json.loads(path.read_text())
    return build('S1',loader,Q,suffix)
def evaluate(name,level,kind,Q):
    start=d.clock()
    rows=[];white=[];known=[]
    for f in h.FS:
        z,e,q=anchors(name,f,level,kind)
        c,r,w=h.plan(name,f)
        l,ix=h.states(f,c,r,Q=Q)
        y,i=h.drive(z,l,ix)
        j=d.jac(e,i*h.gain(name),q)
        J=scaled(j,w,h.SIG)
        white.append(J)
    A=np.vstack(white)
    s,v=la.svdvals(A),la.svdvals(proj(A)[0])
    cert=bound(level,kind,Q)
    return dict(name=name,level=level,background=kind,Q=Q,r=int((s>=1).sum()),
         ro=int((v>=1).sum()),s1_bound=cert['raw_bound'],s1_cap=cert['cap'],
         next_s=s[cert['cap']],above=int((s>=1).sum())-cert['cap'],**d.runtime(start))
def run(specs=SPECS):
    start=d.clock()
    rows=[evaluate(name,*item) for item in specs for name in ['S1','S2','S3']]
    d.table(DATA/'sensitivity.csv',rows)
    d.dump(DATA/'sensitivity_time.json',d.runtime(start))
    for row in rows:print(row,flush=True)
if __name__=='__main__':
    kernel()
    if '--pre' in sys.argv:
        for item in SPECS[:4]:print(bound(*item),flush=True)
    else:
        for item in SPECS:
            if label(*item):bound(*item,force=('--fresh' in sys.argv))
        run()

