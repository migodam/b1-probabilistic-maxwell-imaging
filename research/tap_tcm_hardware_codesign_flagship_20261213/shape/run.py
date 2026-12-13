"""Online-only geometric supplement. The release replay location is isolated from sealed estimates."""
from sieve import *
import argparse
from pathlib import Path
def table(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.csv')
    with tmp.open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)
def inputs(arm,cohort):
    with np.load(d.DATA/'legal'/f'{arm}_main_{cohort}.npz') as f:y=f['y']
    assert y.shape==(8,4,20,10) and np.isfinite(y).all()
    a,c=inv.build(arm)
    return a,c,{'y':y}
def solve(arm,cohort,out):
    start=d.clock()
    a,c,packet=inputs(arm,cohort)
    pre=d.runtime(start)
    tag=f'{arm}_{cohort}'
    folder=out/tag
    folder.mkdir(exist_ok=True,parents=True)
    rows=[];history=[]
    for j in range(8):
        dest=folder/f'{j+1:02d}.npz'
        if dest.exists():raise FileExistsError(dest)
        t=d.clock()
        job=inv.Raw(a,c,packet,j,'empty',arm)
        with np.load(inv.fitpath(arm,'main',cohort,'primary','empty',j)) as f:x=f['x'].ravel().copy()
        assert x.shape==(512,) and np.isfinite(x).all() and x.min()>=0 and x.max()<=4
        result,hist,pc=estimate(job,x)
        assert len(hist)==13
        i=result['winner']
        assert int(i)==np.argmin(result['score'])
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**result)
        os.replace(tmp,dest)
        cost=d.runtime(t)
        rows.append(dict(arm=arm,cohort=cohort,j=j+1,winner=i,kind=hist[i]['kind'],chi0=hist[0]['chi'],
                         chi=hist[i]['chi'],score=hist[i]['score'],dof=hist[i]['dof'],
                         nraw=len(hist),max_res=max(r['residual'] for r in hist),
                         proxy_sec=pc['sec'],proxy_cpu=pc['cpu'],**cost))
        history.extend(dict(arm=arm,cohort=cohort,j=j+1,**r) for r in hist)
    table(out/f'fit_{tag}.csv',rows)
    table(out/f'history_{tag}.csv',history)
    cost=d.runtime(start)
    table(out/f'cost_{tag}.csv',[dict(arm=arm,cohort=cohort,n=len(rows),
                                     pre_sec=pre['sec'],pre_cpu=pre['cpu'],**cost)])
    print(tag,'completed',len(rows),'max_res',max(r['max_res'] for r in rows),cost,flush=True)
def arguments():
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['new','confirm'])
    parser.add_argument('arms',nargs='+',choices=['S1','S2','S3'])
    parser.add_argument('--out',type=Path,default=d.SCR/'shape'/'replay')
    return parser.parse_args()
if __name__=='__main__':
    args=arguments()
    for arm in args.arms:solve(arm,args.cohort,args.out)

