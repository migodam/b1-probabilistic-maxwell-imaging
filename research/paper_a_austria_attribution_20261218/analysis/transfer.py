"""Offline regularized resolution of the archived wall contrast. Not a reconstruction."""
from sampling import *
from scipy.linalg import cho_factor,cho_solve
from haar_score import bore
from study import read
def run():
    wall=time.perf_counter();cpu=time.process_time()
    d=bore();d/=norm(d)
    rows=[];audit=[]
    fig=[]
    for a,m,mode in product([2,0],METHODS,['prefix','last']):
        with np.load(filename(a,m,mode)) as z:
            A=z['A'];x=z['x']
        tag=dict(a=a,case=labels[a],method=m,mode=mode)
        K=A@A.T;f=A@d
        for scale in (.3,.003):
            lam=scale*np.trace(K)/8000.
            groups={'all':range(6),'strong':range(3),'weak':range(3,6)}
            groups.update({f'{j+1}+{k+1}':(j,k) for j,k in combinations(range(6),2)})
            main={}
            for name,grp in groups.items():
                ix=(np.array(grp)[:,None]*272+np.arange(272)).ravel()
                H=K[np.ix_(ix,ix)];q=f[ix]
                H.flat[::len(H)+1]+=lam
                w=cho_solve(cho_factor(H,check_finite=False),q,check_finite=False)
                rel=norm(H@w-q)/norm(q);assert rel<1e-8
                gain=q@w;pure=(q@q)/(q@q+lam)
                assert -1.e-10<=gain<=pure+1.e-9
                main[name]=gain
                rows.append(dict(**tag,ridge=scale,lambda0=lam,group=name,scalar=pure,free=gain,ratio=gain/pure,
                   relative_residual=rel,cost_of_nuisance=1-gain/pure))
                if name=='all':
                    u=A.T@w;delta=norm(u-d)
                    assert abs(d@u-gain)<1.e-10
                    layers=spread(np.stack([d,u]))[1:]
                    audit.append(dict(**tag,ridge=scale,error=delta,norm=norm(u),alignment=cosine(d,u),
                        **{lab:l[0]@l[1] for lab,l in zip(levels[1:],layers)}))
                    if a==2 and scale==.3 and mode=='last':fig.append(u)
            assert max(main.values())<=main['all']+1.e-10
            if m=='VPD':
                v=next(r for r in read('haar_bore') if int(r['a'])==a and r['mode']==mode and float(r['ridge'])==scale)
                assert abs(main['all']-(1-float(v['all_inv'])/float(v['prior'])))<1e-8
    dump('transfer',rows);dump('reconstruction',audit)
    dump('transfer_time',[dict(wall=time.perf_counter()-wall,cpu=time.process_time()-cpu)])
    np.savez(out/'offline_impulse.npz',true=d,methods=METHODS,recovery=np.stack(fig))
    print(len(rows),'conditional responses checked')
if __name__=='__main__':run()
