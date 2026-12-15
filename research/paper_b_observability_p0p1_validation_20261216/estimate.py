"""Reconstruction takes only noisy y, nominal layouts, and sphere derivatives.
Neither generator nor offline scorer is imported here.
"""
from study import *
import strong, vvna
from functools import lru_cache
from fit_b import v as archived_solver
assert archived_solver is v
def expanded(y):
    out=np.zeros((*y.shape[:-1],4,4),complex)
    i,j=h.U;out[...,i,j]=out[...,j,i]=y
    return out
def damp(S,delta):
    # complex conjugate of L_T under the positive-time convention
    return np.linalg.inv(np.eye(4)+delta*.5*(np.eye(4)+S))
class Bilateral(v.Raw):
    def __init__(self,*args,delta):
        super().__init__(*args)
        self.delta=delta
        self.meas=expanded(self.y+self.s0)
        self.Lm=damp(self.meas,delta)
    def evaluate(self,x):
        rows=[];gap=[];nets=[];raw=[];err=0.
        for k,(a,c) in enumerate(zip(self.models,self.cfg)):
            z,e,res=v.wave(a,x);err=max(res,err)
            s,i=h.block(z,c);S=expanded(s);L=damp(S,self.delta)
            w=np.sqrt(c[2])[:,None]/h.SIG
            gap.append((h.upper(L@(S-self.meas[k])@self.Lm[k])*w).ravel())
            rows.append(d.jac(e,i@L,a[-1])*np.repeat(w,10,axis=0))
            nets.append(z);raw.append((s-self.y[k]-self.s0[k])*w)
        assert err<1e-8
        return d.real(np.vstack(rows)),d.real(np.concatenate(gap)),np.asarray(nets),np.asarray(raw),err
class Soft:
    def __init__(self,problem,uv):
        self.problem=problem
        self.U,self.V=uv
    def evaluate(self,x):
        J,r,z,y,e=self.problem.evaluate(x)
        return J-self.V@(self.U.T@J),r-self.V@(self.U.T@r),z,y,e
@lru_cache(1)
def setup(n):
    st=d.clock()
    M=[model(n,f) for f in h.FS]
    C=[cfg(n,f) for f in h.FS]
    with np.load(WORK/'nominal'/(label(n)+'.npz')) as inp:
        u,s,_=la.svd(inp['B'],full_matrices=False,check_finite=False)
    uv=u,u*(1-1/np.sqrt(1+s*s/3))
    return M,C,uv,d.runtime(st)
def raw_problem(n,m,c,y,uv=None):
    if n==VV:
        p=strong.Strong(m,c,{'y':y[None]},0,'empty','passive')
        if uv is not None:
            # Undo economy QR without changing its norm, so that all 1600
            # real rows align with the nominal differential uncertainty B.
            vv=[]
            for (z,_,_),cf in zip(p.vv,c):
                i=h.block(z,cf)[1];wt=np.repeat(np.sqrt(cf[2])/h.SIG,10)
                vv.append((z,vvna.derivative(i)*wt[:,None],np.zeros(200,complex)))
            p.vv=vv
    else:p=v.Raw(m,c,dict(y=y[None]),0,'empty',n)
    return p if uv is None else Soft(p,uv)
def series(n,m,c,y,how,uv,extra):
    if how in ('zero','soft','sphere'):
        p=raw_problem(n,m,c,y,uv if how=='soft' else None)
        q=v.solve(p,'primary',48+extra,start=d.ball(8) if how=='sphere' else None)
        q['stages']=[len(q['hist'])]
        if n==VV:
            pp=p.problem if how=='soft' else p
            q.update(networks=np.stack([a[0] for a in pp.vv]),network_stats=pp.trace)
        return q
    assert how in ('continuation','VPD','restart')
    deltas=(4.,1.,.25,0.) if how=='VPD' else (0.,)*4
    x=np.zeros(512);steps=[];stops=[];xs=[];hist=[]
    for k,delta in enumerate(deltas):
        nt=k+1 if how=='continuation' else 4
        args=m[:nt],c[:nt],dict(y=y[None,:nt]),0,'empty',n
        p=Bilateral(*args,delta=delta) if delta else v.Raw(*args)
        q=v.solve(p,'primary',8 if k<3 else 24+extra,start=x)
        x=q['x'];steps.append(len(q['hist']));xs.append(x)
        stops.append(q['stop']);hist.append(q['hist'])
    q.update(hist=np.vstack(hist),stage_x=xs,stages=steps,stage_stops=stops)
    return q
def methods(n,a):
    if a or n==VV:return ['zero']
    return ['zero','sphere','continuation']+(['VPD','restart'] if n in ('G3','R3') else [])
def inverse(job):
    n,a,j=job
    metal='S1' if n==VV else n
    m,c,uv,elapsed=setup(metal)
    with np.load(legal(metal,a)) as f:y=f['y'][j]
    sequence=methods(n,a)
    spent=0
    for how in sequence:
        for extra in (0,96):
            p=pred(n,a,j,how,bool(extra))
            if not p.is_file():
                p.parent.mkdir(parents=True,exist_ok=True)
                st=d.clock();q=series(n,m,c,y,how,uv,extra)
                timing=d.runtime(st);spent+=timing['sec']
                assert np.all(np.isfinite(q['x'])) and len(q['hist'])<=48+extra
                safe(p,**q,rms=la.norm(q['raw'])/40,**timing)
            with np.load(p) as rec:
                if how=='zero' and not extra and n in ARMS and float(rec['rms'])>1.25:
                    sequence.append('soft')
                if str(rec['stop'])!='limit':break
    return (n,a,j+1,len(sequence),round(spent,2))
def batch(workers):
    todo=[(m,a) for n,a in cases() for m in ([n,VV] if n=='S1' else [n])]
    start=time.time()
    with get_context('spawn').Pool(int(workers)) as w:
        while todo:
            jobs=[]
            for n,a in todo[:]:
                metal='S1' if n==VV else n
                if legal(metal,a).exists() and (WORK/'nominal'/(label(metal)+'.npz')).exists():
                    jobs.extend((n,a,j) for j in range(10));todo.remove((n,a))
                    if len(jobs)>=30:break
            if not jobs:
                if time.time()-start>7200:raise RuntimeError(('Missing acquisition',todo))
                time.sleep(3);continue
            for row in w.imap_unordered(inverse,jobs,chunksize=2):
                print(time.strftime('%T'),*row,flush=True)
def lock():
    rows=[]
    for metal,a in cases():
        for n in ([metal,VV] if metal=='S1' else [metal]):
            for j in range(10):
                lst=methods(n,a)
                with np.load(pred(n,a,j)) as r:
                    if n in ARMS and float(r['rms'])>1.25:lst.append('soft')
                for how in lst:
                    for extended in [False,True]:
                        p=pred(n,a,j,how,extended)
                        with np.load(p) as rec:
                            assert rec['x'].shape==(512,) and rec['raw'].shape==(4,20,10)
                            assert min(rec['x'])>=0 and max(rec['x'])<=4
                            assert abs(la.norm(rec['raw'])/40-float(rec['rms']))<1e-9
                            rows.append(dict(layout=n,assembly=a,target=j+1,method=how,budget=144 if extended else 48,
                               nfev=len(rec['hist']),stop=str(rec['stop']),path=str(p.relative_to(WORK)),bytes=p.stat().st_size))
                            if str(rec['stop'])!='limit':break
    assert len(set(r['path'] for r in rows))==len(rows)
    assert len([r for r in rows if r['budget']==48 and r['method']=='zero'])==790
    stamp=WORK/'locked_predictions.json'
    if stamp.exists():
        assert read(stamp)['rows']==rows
    else:
        d.dump(stamp,dict(time=time.strftime('%Y-%m-%d %T %z'),rows=rows))
    print('Predictions sealed',len(rows),read(stamp)['time'])
if __name__=='__main__':
    if sys.argv[1]!='seal':batch(sys.argv[1])
    lock()
