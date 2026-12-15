"""Retain all promoted and infeasible hardware. Same code generator stream per tone."""
from common_b import *
from fast import FastBox,fastmodel
import codesign,fine
from types import SimpleNamespace
from multiprocessing import get_context
from scipy.spatial.distance import pdist
def base(name):return OUT/'high'/name
def promote(name):
    here=base(name);here.mkdir(parents=True,exist_ok=True)
    verdict=here/'status.json'
    if verdict.exists():return read(verdict)
    st=d.clock();g=gs()[name];marg={};ps={};tm=0.;err=0.;ok=True
    for f in (3.5,3.15,2.7,3.):
        fn=here/f'{f}.npz'
        if not fn.exists():
            b=FastBox(g,f)
            z=b.zp;zb,r=fine.one(b,d.ball(16).reshape((16,)*3))
            assert r<1e-9
            t=time.perf_counter()
            fastmodel(name,f,g,box=b)
            tm+=time.perf_counter()-t
            safe(fn,z=z,zb=zb,r=r)
            del b
        a=np.load(fn)
        ps[f]=h.powers(a['z'],a['zb'],f,h.CODES)
        marg[f]=first_margin(ps[f],f)
        if marg[f]<=0:ok=False;break
    out={}
    if ok:
        plan={};empty=[];ball=[];hold=[];initial=[];rawh=[]
        for f in h.FS:
            a=assembled(name,f)
            old=codesign.model
            codesign.model=SimpleNamespace(model=lambda *args:a)
            try:
                cf,row=codesign.select('S1',f,ps[f],target[f],np.random.default_rng(1213000+round(f*100)))
            except AssertionError:
                ok=False;break
            finally:codesign.model=old
            err=max(err,row['err_db']);plan[str(f)]=cf
            cfg=config(plan,f)
            for x,J,H,c in [(np.zeros(512),empty,None,cfg),(d.ball(8),ball,hold,cfg),(d.ball(8),initial,rawh,basecfg(f))]:
                j,k,zb,e=block(a,f,c,x);J.append(j)
                if H is not None:H.append(k)
            del a
        if ok:
            assert err<1e-7
            d.dump(here/'plan.json',plan)
            ref=metric(np.vstack(empty),hold,8)
            out=dict(id=name,empty=ref['rank'],empty_odd=ref['odd'],empty_D=ref['D'],**metric(np.vstack(ball),hold,8),
                **{'probe_'+k:z for k,z in metric(np.vstack(initial),rawh,8).items()},echo_db=err,
                separation=pdist(d.stations(g)[0]).min(),TCM=read(OUT/'coarse'/f'{name}.json')['TCM'])
            d.dump(here/'metrics.json',out)
    out=dict(id=name,ok=ok,stage=('balanced' if ok else ('outside hull' if min(marg.values())<=0 else 'no plan')),margin=min(marg.values()),nf=len(marg),mat_s=tm,**d.runtime(st))
    print('PROMOTE',name,out['stage'],round(out['margin'],4),round(out['sec'],1),flush=True);d.dump(verdict,out);return out
def shortlist():
    pool=[r for r in csvread(OUT/'pool.csv')[3:] if float(r['margin'])>0]
    wants={k:([r['id'] for r in sorted(pool,key=lambda r:-float(r[k]))],2) for k in ('D','E','separation','TCM','PL3','PL4')}
    for letter in 'RGML':wants[letter]=([r['id'] for r in pool if r['id'][0]==letter],3 if letter=='R' else 1)
    return wants
def run(jobs=3):
    wants=shortlist()
    seen={};keys=['S1','S2','Flat']
    with get_context('spawn').Pool(jobs) as par:
        while True:
            todo=list(keys)
            for role,(order,count) in wants.items():
                n=0
                for name in order:
                    if name not in seen:todo.append(name);n+=1
                    elif seen[name]['ok']:n+=1
                    if n>=count:break
            todo=list(dict.fromkeys(k for k in todo if k not in seen))
            if not todo:break
            d.dump(OUT/'promoting.json',todo)
            for r in par.imap_unordered(promote,todo,chunksize=1):seen[r['id']]=r
    checked=[seen[name] for name in gs() if name in seen]
    rows=[read(base(row['id'])/'metrics.json') for row in checked if row['ok']]
    d.table(OUT/'trials.csv',checked);d.table(OUT/'balanced.csv',rows)
    kept={k:[i for i in order if i in seen and seen[i]['ok']][:total] for k,(order,total) in wants.items()}
    d.dump(OUT/'shortlist.json',kept)
    pick={k:max(rows,key=lambda r:r[k])['id'] for k in ('D','E','separation','TCM','PL3','PL4')}
    pick.update({k:idx[0] for k,idx in kept.items() if k in ('R','G','M','L') and idx})
    pick.update(probeD=kept['D'][0],probeE=kept['E'][0])
    assert all(read(base(pick[k])/'metrics.json')[k]>=r[k] for r in rows for k in ('D','E','PL3','PL4','TCM','separation'))
    pick.update(S1='S1',S2='S2')
    if 'Flat' in {r['id'] for r in rows}:pick['Flat']='Flat'
    d.dump(OUT/'picks.json',pick)
    print('PICKS',pick)
if __name__=='__main__':
    if sys.argv[1]=='run':run(int(sys.argv[2]))
    else:
        for name in sys.argv[1:]:promote(name)
