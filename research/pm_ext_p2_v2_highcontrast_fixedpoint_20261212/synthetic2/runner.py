"""Reproducible anonymous inversion and sealing. No access to any reference waves or labels."""
from fit import *
import tarfile
def forecast(grid,codes,out,name,limit=None):
    source=out/'runs'/name
    desc=json.loads(source.with_suffix('.json').read_text())
    h=desc['history']
    subset=[(r['train'],r['i']) for r in h if r['n']==FINE and r['nf']==4 and (limit is None or r['seconds']<=limit)]
    if not subset:return None
    j=min(subset)[1]
    with np.load(source.with_suffix('.npz')) as data:
        family=h[j]['family']
        d=len(metadata(family)[0])
        v=tensor(data['params'][j,:d],t.float32)
        S=data['scat'][j]
    start=clock()
    x=field((family,v),grid)
    st=grid.fields(x,5)
    h1=np.array([z[16:]@q@load_transfer(s,ACTIVE,c) for s,c,z,q in zip(st.S[:4],codes,st.Z,st.Q)])
    h2=coded(st.S[4],codes[4])
    diff=np.linalg.norm(st.S[:4]-S)/np.linalg.norm(S)
    assert diff<3e-5,diff
    sync()
    key='full' if limit is None else f'wall{int(limit)}'
    p=out/'predictions'/key/(name+'.npz')
    write_npz(p,x=arr(x).reshape((FINE,)*3),h1=h1,h2=h2,grid=FINE,selected=j,
              seconds=clock()-start,rcols=st.rcols,network_replay=diff,params=arr(v),family=family)
    return p
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('tag')
    pa.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    pa.add_argument('--ids',nargs='+')
    pa.add_argument('--prefix',type=int,default=0)
    args=pa.parse_args()
    pack=ART/'train'/args.tag
    cases=sorted(p.stem for p in pack.glob('u*.npz'))
    if args.ids:
        assert set(args.ids)<=set(cases)
        cases=args.ids
    assert cases
    with np.load(pack/'design.npz') as b:codes=b['gamma']
    out=ART/args.tag
    out.mkdir(parents=True,exist_ok=True)
    sources={f:digest(HERE/f) for f in ('grid.py','geometry.py','wave.py','fit.py','runner.py')}
    if (out/'source.json').exists():assert json.loads((out/'source.json').read_text())==sources
    write_json(out/'source.json',sources)
    t0=clock()
    grids=setup()
    predgrid=Compact(FINE,True)
    predgrid.lat=lattice(FINE)
    assembly=clock()-t0
    warm_s=warm(grids)
    print('setup',assembly,'warm',warm_s,'device',t.cuda.get_device_name(),flush=True)
    archives={}
    pfx=args.prefix
    for i,ident in enumerate(cases):
        j=i%len(args.arms)
        order=args.arms[j:]+args.arms[:j]
        paths=[]
        payments={}
        for m in ['common',*order]:
            name=ident+'_'+m
            p=out/'runs'/(name+'.json')
            if p.exists():
                record=json.loads(p.read_text())
                assert record['data_sha']==digest(pack/(ident+'.npz'))
            elif m=='common':
                obj=Run(grids,pack,ident,m,out)
                candidates=obj.screen()
                record=obj.save(candidates)
                del obj
            else:
                obj=Run(grids,pack,ident,m,out,init_s)
                obj.fit(candidates)
                record=obj.save()
                del obj
            payments[m]=record['paid_s']
            if m=='common':
                candidates=[(r[0],(r[1],tensor(r[2],t.float32)),r[3]) for r in record['kept']]
                init_s=record['arm_s']
            paths.extend([p,p.with_suffix('.npz')])
        print('training',ident,payments,flush=True)
        for m in order:
            name=ident+'_'+m
            for limit in [None]+([pfx] if pfx and payments[m]>pfx else []):
                f=forecast(predgrid,codes,out,name,limit)
                if f:paths.append(f)
        for p in paths:archives[str(p.relative_to(out))]=digest(p)
        fn=out/(ident+'.tgz')
        with tarfile.open(fn.with_suffix('.tmp'),'w:gz',compresslevel=2) as tar:
            for p in paths:tar.add(p,arcname=p.relative_to(out))
        os.replace(fn.with_suffix('.tmp'),fn)
        print('complete',ident,'elapsed',clock()-t0,'MiB',fn.stat().st_size/2**20,flush=True)
    receipt=dict(complete=True,cases=cases,methods=args.arms,assembly=assembly,warmup=warm_s,
                 overall=clock()-t0,source_sha256=sources,files=archives,prefix=pfx)
    write_json(out/'sealed.json',receipt)
    print('sealed',digest(out/'sealed.json'),receipt['overall'],flush=True)
if __name__=='__main__':main()
