"""Small independent checks, no scoring labels needed."""
from assess import metrics
from stats_open import compare,pairwise,sign_p
from study import *
from io_utils import up
from information import margin,prior,ld
from scipy.linalg import eigvalsh
def run():
    rng=np.random.default_rng(31224)
    z=dict(x=np.zeros((12,12,12)),h1=rng.normal(size=(4,24,2,4))+1j,h2=rng.normal(size=(24,4,4))+1j)
    z['x'][3:7,4:8,2:5]=1.1
    t=dict(x_fine=up(z['x'])*.95,x_projected=z['x']*.95,centers=np.array([[-.1,-.03,-.25]]),
        core_masks=(z['x']>0)[None],core_values=[1.045])
    for h in ('h1','h2'):
        for tag,val in [('clean',1.01),('70',.99),('blank',0),('sigma_70',.1)]:
            t[h+'_'+tag]=val*z[h] if tag!='sigma_70' else val
    m,r=metrics('sparse_01',70,z,t)
    m.update(converged=True,rel_l2_at_16=.15,rel_l2_at_40=.055)
    table={(n,s,k,a):m for n in TARGETS for s in SNRS for k in KS for a in arms(k)+('serial_native','pipe_native','wire','uniform')}
    count=0
    for k in KS:
        for a,b,j in pairwise(k):
            result=compare(table,TARGETS,'classic',k,a,b,j,[],[],[])
            assert result['pass5']==6 and result['p_lower']==1 and result['rel_l2_ratio']==1
            count+=1
    assert sign_p(-np.ones(6))==1./64 and sign_p(np.ones(6))==1.
    # Independent finite clock recurrence vs generalized determinant identity.
    err=0.
    for k in (12,16,24):
        d0,sg=base(70,k)
        d=64*d0
        for lag in (0,4):
            x=rng.normal(size=(k,6,64))
            g=x.transpose(0,2,1)@x
            mats=g.reshape(k//4,4,64,64).sum(1)
            fixed=1+lag//4
            tail=mats[fixed:]
            mult=len(tail) if lag else 1
            scale=np.arange(1,mult+1)/mult if lag else np.ones(len(tail))
            p=prior()+g.sum(0)
            w=(tail*scale[:,None,None]).sum(0)
            ref=float(ld(p)-ld(prior())-1)
            row,e=margin(p,w,d/mult,ref)
            assert row['feasible'] and row['threshold_ms']>0
            b=(d+.192) if lag else 0.
            for wall in (0,.015,.492,b+.005,b+.4*d/mult):
                penalty=0;acc=prior()+mats[:fixed].sum(0)
                for q in tail:
                    penalty=max(0.,wall-b+(penalty if lag else 0))
                    acc+=q*(1-penalty/d)
                exact=ld(acc)-ld(prior())-ref
                formula=1+np.log1p(-e*max(wall-b,0)*mult/d).sum()
                err=max(err,abs(exact-formula))
    assert err<1.e-10
    print('identity controls',count,'H1/H2',m['h1_count'],m['h2_count'],'max clock discrepancy',err)
if __name__=='__main__':run()
