"""Gaussian reference only, independent of the blind measurements."""
from common import METHODS, HERE, writer, np
from scipy.integrate import quad
from scipy.special import gammaln
from invert import weights


def moments(m):
    d = 20 if m=='BlockT' else 2
    h = d/2
    # T times chi-square(d) density divided by d is chi-square(d+2).
    def integrand(t, exponent):
        v = np.zeros(d//2, complex)
        v[0] = np.sqrt(t)
        w = weights(v, m)[1][0]
        return np.exp(h*np.log(t) - t/2 - (h+1)*np.log(2.) - gammaln(h+1)) * w**exponent
    pieces = [(0.,2.45**2),(2.45**2,np.inf)]
    vals, errors = [], []
    for exponent in (1,2):
        out = [quad(integrand,a,b,args=(exponent,),epsabs=1e-11,epsrel=1e-11) for a,b in pieces]
        vals.append(sum(x[0] for x in out))
        errors.append(sum(x[1] for x in out))
    A, B = vals
    efficiency = A**2/B
    assert 0 < efficiency <= 1+1e-12 and max(errors) < 1e-9
    return dict(method=m,dimension=d,A=A,B=B,gaussian_efficiency=efficiency,
                variance_ratio=1/efficiency,integration_error_max=max(errors))


if __name__ == '__main__':
    rows = [moments(m) for m in METHODS]
    writer(HERE/'efficiency.csv',rows)
    for r in rows:
        print(r['method'], r['gaussian_efficiency'])
