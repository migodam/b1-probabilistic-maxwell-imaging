"""Offline fine-grid check, with exact voxel intersections and no new fitting."""
from model import *
from math import lcm
E=HERE/'evidence'
def volumes(x,n,m):
    # Use integer endpoints on lcm(n,m) in each direction.
    N=lcm(n,m)
    i=np.arange(n)[:,None];j=np.arange(m)[None,:]
    low=np.maximum(i*(N//n),j*(N//m))
    high=np.minimum((i+1)*(N//n),(j+1)*(N//m))
    b=np.maximum(0,high-low)
    assert np.all(b.sum(0)==N//m) and np.all(b.sum(1)==N//n)
    def avg(t):
        return np.einsum('abc,ai,bj,ck->ijk',t.reshape(n,n,n),b,b,b,optimize=True).ravel()/(N//m)**3
    v=avg(x)
    occ=avg((x>=.3).astype(np.int64))
    assert np.isclose(occ.mean(),(x>=.3).mean()) and np.isclose(v.mean(),x.mean())
    e0=np.mean(x*x)
    floor=np.sqrt(max(0,1-(v@v)/(m**3*e0)))
    cum=np.cumsum(np.sort(occ)[::-1])
    best=(cum/(occ.sum()+np.arange(1,m**3+1)-cum)).max()
    return v,occ,e0,floor,best

def run():
    est=np.load(E/'transfer_estimates.npz')
    scores=list(csv.DictReader((E/'transfer_scores.csv').open()))
    allrows=[];limits=[]
    for n in [24,32]:
        for case in sorted(set(r['case'] for r in scores)):
            with np.load(BASE/'transfer/Cover'/str(n)/'offline'/(case+'.npz')) as f:
                x=f['xs'].ravel()
                for m in (24,16,12,6):
                    v,occ,e0,floor,best=volumes(x,n,m)
                    limits.append(dict(reference=n,case=case,mesh=m,l2_floor=floor,iou_ceiling=best,
                        excluded=int(floor>=.5 or best<=.5)))
                assert np.allclose(v,f['x'].ravel())
            for row in scores:
                if row['case']!=case or row['reference']!=str(n):continue
                u=est['Cover_'+case+'_'+row['method']].ravel()
                loss=norm(u-v)/norm(v)
                assert abs(loss-float(row['rel']))<1e-12
                fine=np.sqrt(floor**2+(1-floor**2)*loss**2)
                s=u>=.30
                t=np.sum(occ[s])
                iou=t/(occ.sum()+s.sum()-t)
                if n==24:
                    expanded=u.reshape(6,6,6).repeat(4,0).repeat(4,1).repeat(4,2).ravel()
                    assert abs(norm(x-expanded)/norm(x)-fine)<1e-12
                    i=np.sum((x>=.30)&(expanded>=.30))/np.sum((x>=.30)|(expanded>=.30))
                    assert abs(i-iou)<1e-12
                assert fine+1e-12>=floor and iou<=best+1e-12
                mask=x>=.30
                xt=np.mean(x[mask]**2)*mask.mean()
                xbar=volumes(np.where(mask,x,0.),n,6)[0]
                inside=np.sqrt(max(0,1+np.mean(u*u*occ-2*xbar*u)/xt))
                bgrms=np.sqrt(np.mean(u*u*(1-occ))/np.mean(1-occ))
                h=max(float(row[k]) for k in ('H1','H2'))
                allrows.append(dict(case=case,method=row['method'],reference=n,
                    rel=loss,projected_iou=row['iou'],projected_pass=row['pass'],fine_rel=fine,
                    fine_iou=iou,fine_inside=inside,fine_background=bgrms,fine_vol=s.sum()/occ.sum(),
                    H1=row['H1'],H2=row['H2'],fine_pass=int(fine<.5 and iou>.5 and h<.30)))
    assert len(allrows)==216 and len(limits)==144
    save_csv(E/'transfer_fine.csv',allrows)
    save_csv(E/'transfer_limits.csv',limits)
    for n in (24,32):
        for m in (6,12,16,24):
            rows=[r for r in limits if r['reference']==n and r['mesh']==m]
            print(n,m,*[np.round(np.median([r[k] for r in rows]),4) for k in ('l2_floor','iou_ceiling')],
                  'excluded',sum(r['excluded'] for r in rows),'by L2',sum(r['l2_floor']>=.5 for r in rows),'by IoU',sum(r['iou_ceiling']<=.5 for r in rows))
        for met in ('Raw','Local','Decode','Global','Soft','CIE'):
            rows=[r for r in allrows if r['reference']==n and r['method']==met]
            print(n,met,*[round(float(np.median([r[k] for r in rows])),4) for k in ('fine_rel','fine_iou','fine_inside','fine_background','fine_vol')],sum(r['fine_pass'] for r in rows))
if __name__=='__main__':run()
