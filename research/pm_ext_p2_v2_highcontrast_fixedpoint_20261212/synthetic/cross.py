"""Independent Galerkin 16^3 training replay/refinement of continuous geometric hypotheses."""
from shapes import *

def indices(meta):
    h=meta['history']
    s=[meta['selected']]
    groups=[(r['objective'],r['i']) for r in h if r['stage'].startswith('compare_')]
    if groups:s.append(min(groups)[1])
    for name in dict.fromkeys(r['stage'] for r in h if r['stage'].startswith('full_')):
        s.append(min((r['objective'],r['i']) for r in h if r['stage']==name)[1])
    return list(dict.fromkeys(s))

def refine(g,out,src,case,method,setup,nsteps=(4,6)):
    prefix=case+'_'+method
    if (out/'runs'/(prefix+'.json')).exists():return
    p=ShapeProblem(g,case,method)
    orig=src/'runs'/(prefix+'.json')
    meta=json.loads(orig.read_text())
    with np.load(orig.with_suffix('.npz')) as raw:
        params=raw['params']
    selected=indices(meta)
    p.saved.update(init_s=setup,original_meta_sha256=digest(orig),source_indices=selected,
                   coarse_cost_s=meta['seconds'],source_sha256={x:digest(HERE/x) for x in
                   ('vie.py','search.py','shapes.py','cross.py')})
    pool=[]
    for j in selected:
        if not np.isfinite(params[j]).all(): continue
        v=tensor(params[j],t.float32)
        x=p.render(v)
        st=g.fields(x,4,force='direct')
        r=p.record_shape(v,x,st,'screen16',True,kind='cross',index12=j)
        pool.append((r['objective'],v,st))
        print(case,method,'from',j,'n',r['nz'],'delta %.4f'%r['train_delta'],'seconds %.3f'%r['seconds'],flush=True)
    if not pool:
        st=g.fields(p.x0,4,force='direct')
        p.record_shape(None,p.x0,st,'empty16',True,kind='initial')
    else:
        _,v,st=min(pool,key=lambda q:q[0])
        for name,tau,steps in zip(('soft16','polish16'),(2.,0.),nsteps):
            if steps:
                v,st=p.solve_shape(v,st,name,4,steps,tau)
    p.network['params']=np.stack(p.params)
    v=tensor(p.network['params'],t.float32)
    proj=render(v,basis(12)[0],12)
    p.network['trajectory12']=arr(t.nan_to_num(proj,nan=.025))
    stop=p.saved['stages'][-1]['stop'] if p.saved['stages'] else 'replay'
    p.finish(out/'runs',stop)

def forecast16(out,cases):
    start=clock()
    g=Grid(16,FREQUENCIES,held=True,fine=True)
    codes=np.load(LEGAL/'design.npz')['gamma']
    for i in range(5):g.finite_matrix(i)
    sync()
    setup=clock()-start
    paths={}
    for c in cases:
        for method in SHAPES:
            name=c+'_'+method
            src=out/'runs'/name
            for suffix in ['.json','.npz']:
                p=src.with_suffix(suffix)
                paths[str(p.relative_to(out))]=digest(p)
            p=out/'predictions'/'full'/(name+'.npz')
            if not p.exists():
                with np.load(src.with_suffix('.npz')) as a:
                    k=int(a['selected'])
                    x=a['trajectory'][k]
                    x12=a['trajectory12'][k]
                    S=a['scat'][k]
                start,cstart=clock(),cpu()
                st=g.fields(tensor(x,t.float32),5,force='direct')
                h1=np.array([z[16:]@q@load_transfer(s,ACTIVE,c) for s,c,z,q in zip(st.S[:4],codes,st.Z,st.Q)])
                h2=coded(st.S[4],codes[4])
                diff=np.linalg.norm(st.S[:4]-S)/np.linalg.norm(st.S[:4])
                write_npz(p,x=x12.reshape((12,)*3),x16=x.reshape((16,)*3),
                      h1=h1,h2=h2,selected=k,max_residual=st.residual,mvp=st.mvp,rcols=st.rcols,
                      seconds=clock()-start,cpu_seconds=cpu()-cstart,train_network_replay=diff,setup_s=setup,wall_limit=-1)
                print(name,'16^3 H forecast',k,st.residual,diff,flush=True)
            paths[str(p.relative_to(out))]=digest(p)
    write_json(out/'sealed.json',dict(complete=True,methods=SHAPES,cases=cases,prefixes=[],files=paths,
                        forecast_sha256=digest(Path(__file__))))
    print('sealed',digest(out/'sealed.json'),flush=True)

def run():
    par=argparse.ArgumentParser()
    par.add_argument('--batch',choices=['dev4','cross16'],default='dev4')
    args=par.parse_args()
    cases=DEV if args.batch=='dev4' else ALL
    out=SYN/args.batch
    start=clock()
    g=Grid(16,FIT_FREQS,fine=True)
    for i in range(4):g.finite_matrix(i)
    sync()
    setup=clock()-start
    print('setup',setup,flush=True)
    for case in cases:
        for method in SHAPES:
            refine(g,out,SYN/('dev2' if args.batch=='dev4' else 'formal'),case,method,setup)
    del g
    t.cuda.empty_cache()
    forecast16(out,cases)
if __name__=='__main__':run()
