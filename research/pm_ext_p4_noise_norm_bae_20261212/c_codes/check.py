"""Verify complex tangent and IRLS gradients without reading observations or labels."""
from common import np, RUN, coded, METHODS, upper, write_json
from contract import UPPER
from invert import weights, matrix, linalg

def test():
    with np.load(RUN/'legal'/'design.npz') as d:
        b, g = d['background'][0], d['gamma'][0]
    rng = np.random.default_rng(261212485)
    u = b[UPPER]
    v = rng.standard_normal(u.shape) + 1j*rng.standard_normal(u.shape)
    h = 1e-6
    w, j = coded(b, g, derivative=True)
    def response(a):
        return upper(coded(matrix(u+a*v),g)).ravel()
    exact = j@v
    difference = (response(h)-response(-h))/(2*h)
    r = 3.*(rng.standard_normal(len(j))+1j*rng.standard_normal(len(j)))
    scores = dict(load_relative=float(np.linalg.norm(difference-exact)/np.linalg.norm(exact)))
    for m in METHODS:
        _, W = weights(r,m)
        grad = 2*np.vdot(W*r, exact).real
        finite = (weights(r+h*exact,m)[0]-weights(r-h*exact,m)[0])/(2*h)
        scores[m] = float(abs(grad-finite)/max(1.,abs(grad)))
    a = r[:,None]*j
    N = linalg.blas.zherk(1., np.asfortranarray(a), trans=2, lower=0)
    scores['herk'] = float(np.linalg.norm(N-np.triu(a.conj().T@a))/np.linalg.norm(N))
    print(scores)
    assert max(scores.values()) < 2e-6
    write_json(RUN/'checks.json',scores)
if __name__ == '__main__':
    test()
