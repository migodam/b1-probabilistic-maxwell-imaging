"""Rebuild the independent historical 12^3 objects without opening any new evaluation material."""
from common import *
from constrained import calibration,optimize
from oracle import get_B
import fine,gc
def recover(name,fr):
    start=d.clock()
    X=np.load(TOP/'kernel/data/parents.npz')
    old=np.load(TOP/f'data/offline/waves/{name}_main_old_{round(fr*1000)}.npz')
    assert old['n']==12 and np.array_equal(old['id'],X['objects'])
    geo=json.loads((d.DATA/'geometry.json').read_text())[name]
    assert geo==json.loads(str(old['geom']))
    box=d.Box(geo,fr,'main')
    Z=[];dz=[];errors=[]
    for x in X['fine']:
        keep=np.flatnonzero(x)
        p=x.ravel()[keep]
        m=fine.restrict(box,12,keep)
        z,E=d.material(m,p)
        der=-box.q*E.T@(np.repeat(p,3)[:,None]*E)
        Z.append(z)
        dz.append(der)
        step=1e-5
        dp=d.material(m,p*(1+step))[0]
        dm=d.material(m,p*(1-step))[0]
        errors.append(d.rel((dp-dm)/(2*step),der))
        del m,E
    del box
    err=d.rel(np.stack(Z),old['z'])
    assert err<1e-10 and max(errors)<1e-5
    rec=dict(name=name,GHz=fr,Zrel=err,fdZ=max(errors),**d.runtime(start))
    print(rec,flush=True)
    np.savez_compressed(OUT/f'old_{name}_{round(fr*1000)}.npz',z=np.stack(Z),dz=np.stack(dz),ids=X['objects'],fd=errors)
    return rec
def evaluate(name):
    entries=[]
    for fr in FS:
        src='S2' if name=='S3' else name
        a0=np.load(OUT/f'old_{src}_{round(fr*1000)}.npz')
        Z,D=a0['z'],a0['dz']
        P,ix,wt=calibration(name,fr)
        b=np.stack([get_B(name,fr,z,w) for z,w in zip(Z,D)])
        sols=[optimize(P,v,ix) for v in b]
        entries.append(dict(name=name,fr=fr,plan=b[:,ix]@wt,
           lower=K*np.array([u['lower'] for u in sols]),upper=K*np.array([u['upper'] for u in sols]),
           solutions=sols,best_free=K*b.max(1),free_arg=b.argmax(1)))
    d.dump(OUT/f'old_{name}_matched.json',entries)
    return {k:sum(r[k] for r in entries) for k in ['plan','lower','upper','best_free']}
def main():
    start=d.clock()
    if 'score' not in sys.argv:
        costs=[]
        for name in ['S1','S2']:
            for fr in FS:
                costs.append(recover(name,fr))
                gc.collect()
                outcsv('old_costs',costs)
    results={name:evaluate(name) for name in ['S1','S2','S3']}
    ids=np.load(TOP/'kernel/data/parents.npz')['objects']
    rows=[]
    a0,a1,a2=results.values()
    for j,name in enumerate(ids):
        u=a0['upper'][j]
        rows.append(dict(target=name,S1ceil_over_S1=np.sqrt(u/a0['plan'][j]),S2_over_S1max=np.sqrt(a1['plan'][j]/u),
           S3_over_S1max=np.sqrt(a2['plan'][j]/u),S3max_over_S2max=np.sqrt(a2['lower'][j]/a1['upper'][j]),
           S3max_over_S1max=np.sqrt(a2['lower'][j]/u),S3_over_S1_free=np.sqrt(a2['plan'][j]/a0['best_free'][j]),
           S3_over_S2=np.sqrt(a2['plan'][j]/a1['plan'][j])))
        print(rows[-1],flush=True)
    outcsv('old_ratios',rows)
    write_cost(start,'old')
if __name__=='__main__':main()
