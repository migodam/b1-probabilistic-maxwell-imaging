"""Check the lossless critical line against actual Hermitian eigenvalues."""
from bright import witness,DEST,save_csv
from math import sqrt
def run():
    out=[]
    for r in [5,8,11]:
        t=r*r/4-2.5
        for scale in [.25,.5,1.,2.]:
            g=scale/r
            p=t*g*g
            sharp=sqrt(2.5)-.002
            sufficient=sqrt(r*r/4*(1+p*p/(1+2*p))-t)-.002
            for h in (sharp,sufficient,2.):
                s,lower,actual,comm=witness(r,h,t,g,ell=0)
                exact=(h+.002)**2+t-r*r/4*(1+p*p/(1+2*p))
                scalar=(h+.002)**2+t-r*r/4
                assert abs(exact-actual)<1e-11
                if h==sufficient:assert abs(actual)<1e-11
                if h==sharp:assert abs(scalar)<1e-11
                out.append(dict(r=r,tau=t,normalized_gamma=scale,h=h,necessary=sharp,
                  certificate_threshold=sufficient,scalar=scalar,quadratic=lower,two_mode=actual,formula=exact))
    save_csv(DEST/'threshold.csv',out)
    print('Verified',len(out),'two-dimensional and scalar witnesses')
if __name__=='__main__':run()
