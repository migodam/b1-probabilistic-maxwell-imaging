"""From a relaxed finite-pair Gaussian experiment to lower bounds on any material estimator."""
from pair_core import *
from scipy.integrate import quad
import csv,math
def main():
    t=d.clock();rows=[]
    for group in ('cross','additional'):
        a=np.load(D/(group+'.npz'))
        with open(D/(group+'.csv')) as inp:
            for r in csv.DictReader(inp):
                if r['source']!=r['receiver'] or int(r['dim'])!=64: continue
                u=a['u'][int(r['pair_id'])]
                xnorm=max(la.norm(CENTER+s*R*u/2) for s in [-1,1])/np.sqrt(N**3)
                delta=float(r['rms']);ds=float(r['d_oracle'])
                lower=delta*.5*math.exp(-ds**2/8)
                def integrand(v):return math.exp(-v*v/2)/math.sqrt(2*math.pi)/math.cosh(ds*v/2)
                avg,err=quad(integrand,-12.,12.,epsabs=1.e-13,epsrel=1.e-13)
                exact=delta*.5*math.sqrt(math.exp(-ds**2/8)*avg)
                assert lower<=exact+1.e-12 and exact<=delta/2+1.e-12 and err<1.e-11
                rows.append(dict(arm=r['receiver'],n=r['n'],rms=delta,d_oracle=ds,max_rms=xnorm,lower=lower,
                                 relative_lower=lower/xnorm,optimal_binary_rmse=exact,quad_estimate=err))
    assert len(rows)==16
    d.table(D/'risk.csv',rows)
    d.dump(D/'risk_cost.json',d.runtime(t))
if __name__=='__main__':main()

