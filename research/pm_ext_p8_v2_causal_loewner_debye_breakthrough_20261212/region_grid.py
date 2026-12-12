"""How much of each discretization error lies in a shared 16^3 parameter readout?"""
from b_model import CASES, RUN, HERE, contract
from score_b import read,write,OUT
import numpy as np
def main():
    rows=[]
    meta=read(OUT/'region_crb.csv')
    for case in CASES:
        with np.load(OUT/f'region_{case}.npz') as h:
            G=h['G'];labels=h['labels'];ref=h['delta']
        with np.load(RUN/'vault'/f'{case}.npz') as h:
            gamma=h['real_gamma'];w=h['coded_clean']
        with np.load(RUN/'legal'/f'{case}.npz') as h:sig=float(h['coded_sigma_70'])
        diff={'galerkin':ref}
        for v in ('repeat','prolong'):
            gap=[]
            for i in range(6):
                with np.load(RUN/'checks'/'subcell'/f'{case}_{v}_{i}.npz') as h:
                    gap.append(contract.take_upper(w[i]-contract.coded(h['s'][:16,:16],gamma[i]))/sig)
            u=np.concatenate(gap)
            diff[v]=np.r_[u.real,u.imag]
        for mode in ('fixed','free_tau','free_cole'):
            rec=[r for r in meta if r['case']==case and r['mode']==mode and r['shift']=='0']
            if not rec:continue
            idx=[list(labels).index(q['tissue'])*5+['eps_inf','delta','sigma','log_tau_ps','alpha'].index(q['field']) for q in rec]
            inv=np.linalg.pinv(G[:,idx])
            scores=np.array([inv@v/np.linalg.norm(inv,axis=1) for v in diff.values()])
            for j,r in enumerate(rec):
                np.testing.assert_allclose(scores[0,j],float(r['grid_bias_sigma']),rtol=1e-7,atol=1.e-9)
                rows.append(dict(case=case,tissue=r['tissue'],mode=mode,field=r['field'],sigma=r['std'],
                    **dict(zip(diff,scores[:,j]))))
    write('region_grid.csv',rows)
    for f in ('eps_inf','delta','sigma'):
        a=np.array([[abs(r[k]) for k in diff] for r in rows if r['mode']=='fixed' and r['field']==f])
        print(f,len(a),np.median(a,axis=0),'smaller',sum(a[:,2]<a[:,0]),'within 1',sum(a[:,2]<1.))
if __name__=='__main__':main()
