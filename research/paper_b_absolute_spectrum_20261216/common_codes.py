"""A fixed alphabet subset, separate dwell calibration, no material rank in the search."""
from balance import *
from hull import margin
def slack(P,i):
    # after each of the 20 commands has received its 0.035 minimum
    a=P[i];return margin((1-LOW*20)*a+LOW*a.sum(0)-1)
def change(ts,n,f):
    Q=[powers(t,n,f)/cb.target[f] for t in ts]
    ix,w=codes(n,f)
    original=ix.copy();start=min(slack(p,ix)[0] for p in Q)
    while True:
        status=[slack(p,ix) for p in Q]
        score=min(r[0] for r in status)
        if score>=-1e-10:break
        options=set()
        for p,row in zip(Q,status):
            if row[0]>0:continue
            b=p-1
            for scale in [0,.01,.1,1.,10.]:
                gain=(b@row[1:])/(1.+scale*la.norm(b,axis=1))
                options.update(np.argsort(-gain)[:12])
        # Try modifications with the smallest former dwell first. Never
        # change a command that has just been added.
        moves=[]
        for j in np.argsort(w):
            if ix[j]!=original[j]:continue
            for k in sorted(options-set(ix)):
                trial=ix.copy();trial[j]=k
                sr=min(slack(p,trial)[0] for p in Q)
                moves.append((min(sr,.02),-w[j],-k,j,k,sr))
            if moves and max(moves)[0]>=.02:break
        top=max(moves)
        if top[-1]<=score+1e-10:raise RuntimeError((ts,n,f,score,top))
        ix[top[3]]=top[4]
    return ix,start,score
def archived(tags,base=None):
    base=base or tags
    plans={};details=[];history=[]
    for t in tags:
        plans[t]=dict(plan='Shared_'+'_'.join(base)+'_'+t,policy='recalibrated',complete=True,solvers=[t],audit=[],checks=[],series={})
    for f in FOUR:
        ix=[]
        for n in ARP:
            ids,b0,b1=change(base,n,f)
            old,w=codes(n,f)
            history.append(dict(layout=n,GHz=f,before=b0,after=b1,changed=int((ids!=old).sum()),
                      removed=' '.join(''.join(map(str,h.CODES[i])) for i in old[ids!=old]),
                      added=' '.join(''.join(map(str,h.CODES[i])) for i in ids[ids!=old])))
            ix.append(ids)
        for t in tags:
            A,b=system([t],f,'history')
            old=[codes(n,f)[0] for n in ARP];xold=np.concatenate([codes(n,f)[1]/20 for n in ARP])
            init=lp(A[:,columns(ix)],b,LOW);assert init[0]<5.e-10
            x,delta,flag=closest(A,b,ix,old,xold,init[1])
            actual=[];norm=[];plan=plans[t];s={}
            for n,i,w in zip(ARP,ix,np.split(x*20,2)):
                assert len(np.unique(i))==20 and abs(w.sum()-20)<1e-9 and w.min()>=.035-1e-9
                s[n]=dict(indices=i.tolist(),weights=w.tolist())
                q=get(t,n,f)
                p=w@h.powers(q['z'],q['z16'],f,h.CODES[i])/20
                actual.append(p);norm.append(p/cb.target[f])
                details.append(dict(solver=t,layout=n,GHz=f,primary=p[0],secondary=p[1],reference1=cb.target[f][0],reference2=cb.target[f][1],
                    rel1=norm[-1][0]-1,rel2=norm[-1][1]-1,minimum=w.min(),maximum=w.max(),sum=w.sum(),
                    effective_count=400/(w@w),dwell_distance=np.sqrt(delta)))
            plan['series'][fmt(f)]=s
            gap=abs(norm[0]-norm[1])
            assert np.max(gap)<1e-9 and np.max(abs(np.array(norm)-1))<1e-9
            plan['checks'].append(dict(plan=plan['plan'],policy=plan['policy'],solver=t,GHz=f,selection='shared',
                 first1=actual[0][0],first2=actual[1][0],sphere1=actual[0][1],sphere2=actual[1][1],
                 relative_first=norm[0][0],relative_sphere=norm[0][1],first_gap=gap[0],sphere_gap=gap[1],max_relative=np.max(gap/norm[0])))
            plan['audit'].append(dict(solvers=t,policy=plan['policy'],GHz=f,fixed_minimax=lp(A[:,columns(old)],b,LOW)[0],all_minimax=0.,
                  direction='',support='',separation='',selection='shared',moved=40-len(np.intersect1d(columns(ix),columns(old))),change=delta,quadratic_ok=flag))
    record('common_codes.csv',history);record('common_power.csv',details)
    for t,a in plans.items():d.dump(PLANS/(a['plan']+'.json'),a)
    gather()
def test_transfer():
    hold=['RWG','A6','A7'];rows=[];ok=hold.copy()
    for t in hold+['P6','P7']:
        if not has(t,True):continue
        allowed=True
        for f,n in product(FOUR,ARP):
            group=change(hold,n,f)[0]
            p=powers(t,n,f)/cb.target[f]
            old=codes(n,f)[0]
            req=slack(p,old);new=slack(p,group)
            if new[0]<-1.e-10:allowed=False
            rows.append(dict(solver=t,layout=n,GHz=f,prior=req[0],nx=req[1],ny=req[2],shared=new[0],sx=new[1],sy=new[2]))
        if t not in hold and allowed:ok.append(t)
    record('transfer.csv',rows)
    archived(ok,base=hold)
if __name__=='__main__':test_transfer()
