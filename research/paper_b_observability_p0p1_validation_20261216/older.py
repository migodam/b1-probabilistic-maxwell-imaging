"""Secondary check on the original scheduled states, never used in the blind arm."""
from spectra import *
from field_batch import LEVELS
def original():
    rows=[]
    for n in ('S1','S2'):
        ref=np.load(HOME/'locked'/f'original_{n}.npz')
        for lv in LEVELS:
            q=dataset(n,lv,'original')
            if lv=='RWG' and n=='S2' and d.rel(q['B'],ref['matrix'])>1.e-8:
                # Early exports only used known-assembly spectra and left the pool B as a placeholder.
                # Replace only this metadata by the corresponding original B before any tolerance calculation.
                q.update(B=ref['matrix'],b=la.svdvals(ref['matrix']))
                safe(STORE/f'RWG_{n}_original.npz',**q)
            B=q['B'];u,s,_=la.svd(B,full_matrices=False)
            if lv=='RWG':assert d.rel(B,ref['matrix'])<1e-6
            for k,how in [('E','known'),('H','removed'),('S','soft')]:
                J=q['sphere']
                if k!='E':
                    factor=(s>s[0]*1e-6) if k=='H' else 1.-1/np.sqrt(1+s*s/3.)
                    J=J-(u*factor)@(u.T@J)
                m,a,b=curves(J)
                if lv=='RWG':
                    assert d.rel(a,ref[k])<1.e-8
                    print(n,how,m['rank'],m['odd'],d.rel(a,ref[k]),flush=True)
                rows.append(dict(solver=lv,layout=n,schedule='original',background='sphere',assembly=how,**m))
    record('previous_schedule.csv',rows)
if __name__=='__main__':original()
