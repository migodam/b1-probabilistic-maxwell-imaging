"""Predict held physical channels without opening any scoring arrays."""
from search import *

def choose(history,seconds=None):
    eligible=[r for r in history if r['nf']==4 and (seconds is None or r['seconds']<=seconds)]
    return min(eligible,key=lambda r:r['objective'])

def predict(batch,cases,methods,prefixes,grid=None):
    out=SYN/batch
    start=clock()
    g=Grid(freqs=FREQUENCIES,held=True) if grid is None else grid
    for k in range(5): g.finite_matrix(k)
    codes=np.load(LEGAL/'design.npz')['gamma']
    sync()
    setup=clock()-start
    paths={}
    for case in cases:
        runs={m:out/'runs'/(case+'_'+m) for m in methods}
        metas={m:json.loads(p.with_suffix('.json').read_text()) for m,p in runs.items()}
        first_end=min(r['seconds'] for r in metas.values())
        for m,base in runs.items():
            run=metas[m]
            for suff in ('.json','.npz'):
                fpath=base.with_suffix(suff)
                paths[str(fpath.relative_to(out))]=digest(fpath)
            with np.load(base.with_suffix('.npz')) as b:
                traj=b['trajectory']
                chosen=int(b['selected'])
                assert chosen==run['selected']==choose(run['history'])['i']
                scat=b['scat']
            checks=dict(full=None)
            for v in prefixes:
                if v=='first': checks[v]=first_end
                else: checks['wall'+v]=float(v)
            replay={}
            for prefix,limit in checks.items():
                p=out/'predictions'/prefix/(base.name+'.npz')
                selected=choose(run['history'],limit)
                ix=selected['i']
                x=traj[ix]
                if p.exists():
                    with np.load(p) as a:
                        assert int(a['selected'])==ix and np.array_equal(a['x'].ravel(),x)
                elif ix in replay:
                    with np.load(replay[ix]) as a:
                        data=dict(a)
                    data.update(wall_limit=limit if limit is not None else -1,reused=True)
                    write_npz(p,**data)
                else:
                    start,cstart=clock(),cpu()
                    state=g.fields(tensor(x,t.float32),5,force='direct')
                    h1=np.array([z[16:]@q@load_transfer(s,ACTIVE,c) for s,c,z,q in zip(state.S[:4],codes,state.Z,state.Q)])
                    h2=coded(state.S[4],codes[4])
                    diff=np.linalg.norm(state.S[:4]-scat[ix])/np.linalg.norm(state.S[:4])
                    sync()
                    write_npz(p,x=x.reshape((12,)*3),h1=h1,h2=h2,selected=ix,max_residual=state.residual,
                        mvp=state.mvp,rcols=state.rcols,seconds=clock()-start,cpu_seconds=cpu()-cstart,
                        train_network_replay=diff,setup_s=setup,wall_limit=limit if limit is not None else -1)
                    print(batch,prefix,base.name,ix,'S replay %.3g'%diff,
                        'VIE %.3g'%state.residual,flush=True)
                replay[ix]=p
                paths[str(p.relative_to(out))]=digest(p)
    return paths

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',choices=['dev1','dev2','dev3','formal'],required=True)
    parser.add_argument('--targets',nargs='+',choices=ALL)
    parser.add_argument('--methods',nargs='+',default=list(METHODS))
    parser.add_argument('--prefixes',nargs='*',default=[])
    args=parser.parse_args()
    cases=DEV if args.batch.startswith('dev') else ALL
    targets=args.targets or cases
    assert set(targets)<=set(cases)
    paths=predict(args.batch,targets,args.methods,args.prefixes)
    if tuple(targets)==cases:
        seal=SYN/args.batch/'sealed.json'
        write_json(seal,dict(complete=True,methods=args.methods,cases=targets,prefixes=args.prefixes,
                             files=paths,forecast_sha256=digest(Path(__file__))))
        print(seal.name,digest(seal))
if __name__=='__main__': main()
