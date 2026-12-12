"""All extra measurements use independent saved quadrature, with the same noise seed."""
from replay import *
from depth_fit import changed,ROOT
from score import test,res
NAMES=['shell_e09','hollow_e09','gap_e09']
def make():
    rows=[];ranks=[]
    for k in [26,34,70,114]:
        phi,lam=basis(2*N,(k-26)//2)
        v=aggregate(phi,N)
        a,b=np.triu_indices(k)
        vals=np.linalg.svd(v[:,a,b],compute_uv=False)
        rank=int((vals/vals[0]>1e-12).sum())
        ranks.append(dict(k=k,rank=rank,n=N**3,relative=vals[rank-1]/vals[0],last=vals[-1]/vals[0]))
        if k<70:continue
        for n in ([24,32] if k==70 else [32]):
            phi,lam=basis(n,(k-26)//2)
            f=phi.reshape(-1,k)
            blank,hb,_=measure(FREQ,lam,np.zeros((k,k)))
            dest=ROOT/f'n{n}_k{k}'
            for part in ['legal','offline']:(dest/part).mkdir(exist_ok=True,parents=True)
            for idx,case in enumerate(NAMES):
                with np.load(BASE/str(n)/'vault'/(case+'.npz')) as z:x=z['x'];xs=z['xs']
                V=f.T@(f*np.repeat(xs,3)[:,None])
                S,H,audit=measure(FREQ,lam,V)
                rng=np.random.default_rng(193919+idx)
                def noisy(y):return y+NOISE*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))/np.sqrt(2.)
                sn=noisy(S);hn=noisy(H)
                np.savez_compressed(dest/'legal'/(case+'.npz'),data=sn[:-1])
                np.savez_compressed(dest/'offline'/(case+'.npz'),S=S,H=H,b=blank,hb=hb,sn=sn,hn=hn,x=x)
                rows.append(dict(id=f'pm_p2_v2_pec500_20261212_{case}_n{n}_k{k}',case=case,n=n,k=k,
                   n_train=sn[:-1].size,n_h1=hn[:-1].size,n_h2=sn[-1].size,**audit))
            print('created',k,n,flush=True)
    save_csv(ROOT/'ranks.csv',ranks)
    save_csv(ROOT/'generated.csv',rows)
def grade():
    comparisons=[];scores=[];mats={}
    for case in NAMES:
        def readw(p):
            with np.load(p/(case+'.npz')) as z:return dict(z)
        w={k:readw(ROOT/k/'offline') for k in ['n24_k70','n32_k70','n32_k114']}
        w['n32_k34']=readw(BASE/'32_cut/vault')
        w['n32_k26']=readw(BASE/'32/vault')
        for i,j in [(26,34),(34,70),(70,114),(24,70)]:
            s=w[f'n32_k{i}' if i!=24 else 'n24_k70'];d=w[f'n32_k{j}']
            comparisons.append(dict(case=case,source=i,reference=j,fit=res(s['S'][:-1],d['S'][:-1],d['b'][:-1]),
                    H1=res(s['H'][:-1],d['H'][:-1],d['hb'][:-1]),H2=res(s['S'][-1],d['S'][-1],d['b'][-1])))
    for p in sorted((ROOT/'fits').glob('*.npz')):
        case,method=p.stem.rsplit('_',1)
        packet=ROOT/'n32_k70/legal'/f'{case}.npz'
        with np.load(p) as z:
            x=z['x'];idx=int(z['idx'])
            assert np.array_equal(z['xs'][idx],x)
            assert hashlib.sha256(packet.read_bytes()).hexdigest()==str(z['sha'])
        trace=list(csv.DictReader(p.with_suffix('.csv').open()))
        assert float(trace[idx]['train'])==min(float(r['train']) for r in trace if int(r['in_time']))
        mats[p.stem]=x
        for mode,k in [('n32_k70',70),('n24_k70',70),('n32_k114',70),('n32_k114',114)]:
            op=changed(np.load(packet)['data'],k)
            with np.load(ROOT/mode/'offline'/packet.name) as w:t=test(x,op,dict(w))
            if mode=='n32_k70':assert abs(t['fitn']-float(trace[idx]['train']))<1e-8
            scores.append(dict(case=case,method=method,reference=mode+f'_pred{k}',wall=trace[-1]['sec'],idx=idx,
                    selected_s=trace[idx]['sec'],audits=len(trace),cpu=trace[-1]['cpu'],
                    max_res=max(float(t['residual']) for t in trace),stop='time' if trace[-1]['in_time']=='0' else trace[-1]['reason'],**t))
    save_csv(ROOT/'scores.csv',scores);save_csv(ROOT/'shift.csv',comparisons)
    np.savez_compressed(ROOT/'estimates.npz',**mats)
if __name__=='__main__':
    start=time.monotonic()
    if not (ROOT/'generated.csv').exists():make()
    call('depth_fit.py')
    files=sorted(ROOT.glob('fits/*.npz'))
    assert len(files)==12
    receipt={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (ROOT/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),time.monotonic()-start,flush=True)
    grade()
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[str(f.relative_to(ROOT))] for f in files)
    with ZipFile(BASE.parent/'pec_depth.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    print('complete',time.monotonic()-start,flush=True)
