"""Post-freeze decomposition of cross-material variance, not a regularization target."""
from sampling import *
from long_score import old
def main():
    mats=IDs[:-1];rows=[];detail=[]
    def reference(a):return old.ar.project(old.ar.source(*subj[a])[1],20).ravel()
    def group(arr):
        X=spread(np.stack(arr))
        return X-X.mean(1,keepdims=True)
    ref=group([reference(a) for a in mats])
    for m,mode in product(METHODS,('prefix','last')):
        guess=group([np.load(out/f'{a}_{m}_{mode}.npz')['x'] for a in mats])
        for level,T,X in zip(levels,ref,guess):
            den=(T*T).sum();a=(T*X).sum()/den
            orth=X-a*T;v=(X*X).sum()/den;noise=(orth*orth).sum()/den
            assert abs(v-a*a-noise)<1e-10 and abs((orth*T).sum()/den)<1.e-10
            rows.append(dict(method=m,mode=mode,level=level,var_ratio=v,gain=a,parallel=a*a,orthogonal=noise,
                        centered_error=(a-1)**2+noise,alignment=a/np.sqrt(v)))
    dump('gain',rows)
    with (home/'data'/'sampling_variance.csv').open() as f:v=list(csv.DictReader(f))
    with (home/'data'/'sampling_directions.csv').open() as f:d=list(csv.DictReader(f))
    sel=lambda q,m,p,s: [r for r in q if r['mode']==s and r['method']==m and int(r['a'])!=0 and r['policy']==p]
    col=lambda a,k:np.array([float(r[k]) for r in a])
    for m,mode in product(METHODS,('prefix','last')):
        for p in dict.fromkeys(r['policy'] for r in v if r['mode']==mode):
            a=sel(v,m,p,mode);b=sel(d,m,p,mode)
            assert len(a)==len(b)==7 and [r['a'] for r in a]==[r['a'] for r in b]
            ref=col(sel(v,m,'uniform2',mode),'relative')
            vv=col(a,'relative')
            detail.append(dict(method=m,mode=mode,policy=p,median_variance=np.median(vv),
                mean_good=col(b,'good').mean(),mean_train=col(b,'train').mean(),mean_both=col(b,'both').mean(),
                lower_variance=int(sum(vv<ref)),med_relative_drop=np.median(1-vv/ref)))
    dump('summary',detail)
if __name__=='__main__':main()
