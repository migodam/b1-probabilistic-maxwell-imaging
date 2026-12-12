"""Oracle limits after release of scores. These numbers never enter a solver."""
from evaluate import *
from gallery import GROUPS
from fractions import Fraction as Rat
def blocks(x):return x.reshape(12,2,12,2,12,2).transpose(0,2,4,1,3,5).reshape(-1,8)
def unconstrained(t):
    g=(t>=.3).sum(1)
    G=int(g.sum())
    original=np.maximum(0,10*g-7*(8-g))
    shortfall=int(7*G-original.sum())
    extra=10*g-original
    assert np.array_equal(extra,np.minimum(10*g,7*(8-g)))
    ordered=np.sort(extra)[::-1]
    cumulative=np.r_[0,np.cumsum(ordered)]
    k=int(np.searchsorted(cumulative,max(0,shortfall)))
    assert k==0 or cumulative[k-1]<shortfall<=cumulative[k]
    inter=np.r_[0,np.cumsum(np.sort(g)[::-1])]
    union=G+np.arange(len(inter))*8-inter
    j=int(np.argmax(inter/union))
    limit=float(inter[j]/union[j])
    assert (limit>=.70)==(k==0)
    return dict(n_foreground=G,coarse_cap=limit,intersection=inter[j],union=union[j],
                shortfall_tenths=shortfall,min_refined_blocks=k,
                after_gain_tenths=int(cumulative[k])-shortfall,
                previous_gap_tenths=shortfall-int(cumulative[k-1]) if k else None)
def solve(t,m,c=5.5,threshold=.30):
    assert t.shape==m.shape==(1728,8)
    assert min(t.min(),m.min())>=0. and max(t.max(),m.max())<=c
    s=m.sum(1)
    k=np.arange(9)
    lower=k*threshold;upper=k*c+(8-k)*threshold
    feasible=(s[:,None]>=lower)&((s[:,None]<upper)|((k==8)&(s[:,None]<=8*c)))
    borderline=(np.minimum(abs(s[:,None]-lower),abs(s[:,None]-upper))<1.e-12)&(s[:,None]>0.)
    if borderline.any():
        a,b=Rat(threshold),Rat(c)
        for i,j in zip(*np.nonzero(borderline)):
            j=int(j);v=sum(Rat(float(x)) for x in m[i])
            feasible[i,j]=v>=j*a and (v<=8*b if j==8 else v<j*b+(8-j)*a)
    chosen=(m>=threshold).sum(1);g=(t>=threshold).sum(1)
    assert feasible[np.arange(len(m)),chosen].all()
    best=k[np.where(feasible,abs(k-g[:,None]),99).argmin(axis=1)]
    tp=int(np.minimum(g,best).sum());fp=int(np.maximum(best-g,0).sum())
    iou=tp/(g.sum()+fp)
    actual=np.sum((m>=threshold)&(t>=threshold))/np.sum((m>=threshold)|(t>=threshold))
    assert actual<=iou+1.e-12
    lo=np.full_like(s,-c);hi=-lo
    for _ in range(55):
        mid=(lo+hi)*.5
        p=np.clip(t+mid[:,None],0,c).sum(1)
        less=p<s
        lo=np.where(less,mid,lo);hi=np.where(less,hi,mid)
    closest=np.clip(t+((lo+hi)*.5)[:,None],0.,c)
    assert np.max(abs(closest.sum(1)-s))<5.e-12
    l2=np.linalg.norm(t-m)/np.linalg.norm(t)
    minimum=np.linalg.norm(t-closest)/np.linalg.norm(t)
    assert l2>=minimum-1.e-11
    return dict(actual_iou=actual,iou_cap=iou,true_positive=tp,false_positive=fp,
                lost_foreground=int(g.sum())-tp,actual_l2=l2,l2_floor=minimum,
                fraction_irreducible=float((minimum/l2)**2) if l2>0. else 0.,
                material_blocked=int(iou<.7 or minimum>.30))
def main():
    verify()
    ceilings=records('ceilings')
    limits=[];rows=[];pause=timer()
    for group,panel in GROUPS.items():
        for i,(n,_) in enumerate(panel):
            with np.load(truthfile(group,n)) as z:t=blocks(z['x_fine'])
            c=unconstrained(t)
            assert c['coarse_cap']==float(unique(ceilings,target=n)['maximum'])
            limits.append(dict(group=group,target=n,**c))
            for sn in [70,80]:
                with np.load(Y/f'results/{group}/{group}{i:02d}_{sn}_A.npz') as q:
                    for stage in ['base_material','end_material']:
                        p=solve(t,blocks(q[stage]))
                        rows.append(dict(group=group,target=n,snr=sn,stage=stage,**p))
                        pause()
    write_csv(E7/'block_limits.csv',limits);write_csv(E7/'mass_limits.csv',rows)
    print('Relaxed coarse IoU limits',[(r['target'],r['min_refined_blocks']) for r in limits])
if __name__=='__main__':main()
