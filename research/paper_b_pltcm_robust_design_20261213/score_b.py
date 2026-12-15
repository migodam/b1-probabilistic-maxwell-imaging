"""Offline paired outcomes. Truth and validation waves may only enter here."""
from common_b import *
import acquire,score
from fit_b import fitpath
from acquisition import seedlist
from stress_gen import DOSES
def design_list():
    return {'new':seedlist('new'),'confirm':seedlist('confirm'),**{key:list(dict.fromkeys(read(OUT/'stress_picks.json').values())) for key in DOSES}}
@lru_cache(None)
def hold_model(f):
    return assembled('S1',f)
def predict(x,f):
    a=hold_model(f)
    return score.read(v.wave(a,x)[0],f)-score.read(a[0],f)
@lru_cache(None)
def truths(key):
    x,ids=acquire.truth(key if key in ('new','confirm') else 'new')
    coarse=np.array([d.resample(ref,8) for ref in x])
    if key=='MC8':
        ref=[np.stack([predict(a.ravel(),f) for a in coarse]) for f in (3.,h.TEST)]
        return coarse,ids,ref
    return x,ids,[score.truth_wave('S1','main',key,f) for f in (3.,h.TEST)]
def evaluate(name,key,j,limit=48,fpath=fitpath):
    t=d.clock();dest=fpath(name,key,j,limit)
    sample=key if key in ('new','confirm') else 'MC8'
    x,ids,ref=truths(sample)
    a=np.load(dest);v0=a['x'].reshape((8,)*3)
    primary=d.geometry(v0,x[j])
    h0,o0=(predict(v0.ravel(),f) for f in (3.,h.TEST))
    H=d.rel(h0,ref[0][j]);O=d.rel(o0,ref[1][j])
    valid=H<=.10 and O<=.10
    joint=valid and primary['rel']<=.45 and primary['IoU']>=.65
    row=dict(arm=name,key=key,id=str(ids[j]),limit=limit,**primary,H=H,O=O,dual=int(valid),joint=int(joint),
        Habs=d.rms(h0-ref[0][j]),Oabs=d.rms(o0-ref[1][j]),training=la.norm(a['raw'])/40,
        nfev=len(a['hist']),res=a['hist'][:,6].max(),stop=str(a['stop']),cost=float(a['cost']),kkt=float(a['kkt']),
        sec=float(a['sec']),cpu=float(a['cpu']),setup=float(a['setup']),MiB=float(a['MiB']),score_sec=d.runtime(t)['sec'])
    return row,h0,o0
def aggregate(rows):
    groups={}
    for r in rows:groups.setdefault((r['key'],r['arm']),[]).append(r)
    out=[]
    for (k,b),rs in groups.items():
        out.append(dict(key=k,arm=b,n=len(rs),**{z:np.median([r[z] for r in rs]) for z in ('rel','IoU','inside','bg_rms','H','O','training','volume','nfev')},
           dual=sum(r['dual'] for r in rs),joint=sum(r['joint'] for r in rs),limits=sum(r['stop']=='limit' for r in rs),
           maxerr=max(r['res'] for r in rs),fit_s=sum(r['sec'] for r in rs),cpu=sum(r['cpu'] for r in rs),MiB=max(r['MiB'] for r in rs)))
    return out
def compare(rows):
    out=[]
    for key in dict.fromkeys(r['key'] for r in rows):
        group={n:[r for r in rows if r['arm']==n and r['key']==key] for n in dict.fromkeys(q['arm'] for q in rows if q['key']==key)}
        for a,ra in group.items():
            for b,rb in group.items():
                if a==b:continue
                assert [r['id'] for r in ra]==[r['id'] for r in rb]
                keys=('rel','IoU','inside','bg_rms','H','O')
                diff=np.array([[u[k]-v0[k] for k in keys] for u,v0 in zip(ra,rb)])
                win=diff*np.array([1,-1,1,1,1,1])<-1e-10
                out.append(dict(key=key,arm=a,other=b,n=len(ra),**{k:np.median(diff[:,j]) for j,k in enumerate(keys)},
                       **{k+'_wins':int(win[:,j].sum()) for j,k in enumerate(keys)},four=int(win[:,[0,1,4,5]].all(1).sum())))
    return out
def run(group):
    jobs=({group:seedlist(group)} if group in ('new','confirm') else design_list())
    for key,names in jobs.items():
        for name in names:
            for j in range(8):
                assert fitpath(name,key,j).is_file(),(name,key,j)
    rows=[];long=[]
    reads=OUT/'reads';reads.mkdir(exist_ok=True)
    for key,names in jobs.items():
        for name in names:
            hs=[];os0=[]
            for j in range(8):
                row,h1,o1=evaluate(name,key,j)
                rows.append(row);hs.append(h1);os0.append(o1)
                if row['stop']=='limit':long.append(evaluate(name,key,j,144)[0])
            safe(reads/f'{key}_{name}.npz',H=hs,O=os0)
            print(key,name,round(np.median([r['rel'] for r in rows[-8:]]),4),flush=True)
    for label,table in [('samples',rows),('summary',aggregate(rows)),('paired',compare(rows)),('continued',long)]:
        if table:d.table(OUT/(label+('' if group=='all' else '_'+group)+'.csv'),table)
if __name__=='__main__':run(sys.argv[1])
