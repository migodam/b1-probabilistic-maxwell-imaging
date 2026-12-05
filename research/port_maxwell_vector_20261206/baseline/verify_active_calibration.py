"""Independent small-network checks for active calibration (not full-wave evidence).

All impedances are normalized to a common real reference resistance.  Network
errors are reciprocal passive cascades; six-state measurements are raw S matrices.
Run: python verify_active_calibration.py --out results
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.linalg import sqrtm, svd
from scipy.optimize import linear_sum_assignment


def inv(a):
    return np.linalg.solve(a, np.eye(a.shape[0], dtype=complex))


def right_solve(a, b):
    return np.linalg.solve(b.T, a.T).T


def lft(t, z):
    n = len(z)
    a, b, c, d = t[:n, :n], t[:n, n:], t[n:, :n], t[n:, n:]
    return right_solve(a @ z + b, c @ z + d)


def series(r):
    n = len(r)
    return np.block([[np.eye(n), r], [np.zeros((n, n)), np.eye(n)]])


def shunt(y):
    n = len(y)
    return np.block([[np.eye(n), np.zeros((n, n))], [y, np.eye(n)]])


def cayley(n):
    i = np.eye(n)
    return np.block([[i, -i], [i, i]])


def passive_impedance(n, rng, scale=1.):
    a = rng.normal(size=(n, n)) / np.sqrt(n)
    x = rng.normal(size=(n, n)) / np.sqrt(n)
    return scale * (0.6 * np.eye(n) + 0.25 * a @ a.T + 0.3j * (x + x.T))


def passive_error(n, rng):
    """Real ideal transformer, lossy lines, and passive coupled RLC elements."""
    i = np.eye(n)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    q = q @ np.diag(rng.uniform(.8, 1.2, n))
    transformer = np.block([[q, np.zeros_like(q)], [np.zeros_like(q), inv(q.T)]])
    gamma = rng.uniform(.02, .10, n) + 1j * rng.uniform(.1, .8, n)
    zc = rng.uniform(.8, 1.3, n)
    lines = np.block([[np.diag(np.cosh(gamma)), np.diag(zc * np.sinh(gamma))],
                      [np.diag(np.sinh(gamma) / zc), np.diag(np.cosh(gamma))]])
    r = passive_impedance(n, rng, .15)
    y = passive_impedance(n, rng, .12)
    return series(r) @ lines @ transformer @ shunt(y)


def patterns(n):
    i = np.eye(n)
    lap = np.zeros((n, n))
    for k in range(n - 1):
        v = np.zeros(n); v[k] = 1; v[k + 1] = -1
        lap += np.outer(v, v)
    return [np.zeros((n, n)), i, 2 * i,
            np.diag(np.linspace(.4, 1.7, n)), .7 * i + .35 * lap]


def root_recover(h, y):
    return np.asarray((h + sqrtm(h @ h + 4 * h / y)) / 2, dtype=complex)


def homogeneous_frame(ys, ws):
    n = len(ws[0]); i = np.eye(n)
    k = np.vstack([np.hstack([np.kron(y.T, i), np.eye(n*n),
                             -np.kron(y.T, w), -np.kron(i, w)]) for y, w in zip(ys, ws)])
    _, singular, vh = svd(k, full_matrices=False)
    v = vh[-1].conj()
    blocks = [v[j*n*n:(j+1)*n*n].reshape((n, n), order='F') for j in range(4)]
    t = np.block([[blocks[0], blocks[1]], [blocks[2], blocks[3]]])
    return t, singular


def structured_frame(ys, ws, g=1.):
    """O(n^3) exact frame inversion; noisy cases use it only as initializer."""
    w0 = ws[0]
    delta = [w - w0 for w in ws]
    v1, v2 = delta[1] / g, delta[2] / (2 * g)
    p = 2 * inv(v1) - inv(v2)
    q = (inv(v2) - inv(v1)) / g
    b3 = p @ inv(inv(delta[3]) - q)
    b4 = p @ inv(inv(delta[4]) - q)
    eig, vec = np.linalg.eig(b3)
    target = np.diag(ys[3])
    rows, cols = linear_sum_assignment(abs(target[:, None] - eig[None, :]))
    order = cols[np.argsort(rows)]
    vec = vec[:, order]
    e = inv(vec) @ b4 @ vec
    scales = np.ones(len(w0), dtype=complex)
    for j in range(1, len(w0)):
        scales[j] = scales[j-1] * ys[4][j-1, j] / e[j-1, j]
    d = vec @ np.diag(scales)
    ll = np.linalg.solve(p, d)
    c = q @ ll
    b = w0 @ d
    a = ll + w0 @ c
    return np.block([[a, b], [c, d]])


def six_recover(ys, ws, series_r=1., method='structured'):
    if method == 'structured':
        n_hat = structured_frame(ys, ws[:5])
    else:
        n_hat, _ = homogeneous_frame(ys, ws[:5])
    h = -lft(inv(n_hat), ws[5])
    u = root_recover(h, series_r)
    return inv(u), n_hat


def rel(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def three_ratio(z, d, y, t1=1., t2=2.):
    a0 = z+d
    a1 = d+inv(inv(z)+t1*y)
    a2 = d+inv(inv(z)+t2*y)
    h1, h2 = a0-a1, a0-a2
    p = (t2*inv(h2)-t1*inv(h1))/(t2-t1)
    zr = inv(p)
    yr = inv(t1*zr@(inv(h1)-p)@zr)
    return zr, a0-zr, yr


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261203)
    result = {'seed':20261203, 'normalization':'Z_ref = 1; passive reciprocal single-frequency networks',
              'scope':'Small-network algebra and conditioning checks, not VNA or Maxwell measurements.'}
    clean = []
    for n in (2, 4, 8):
        for case in range(3):
            z = passive_impedance(n, rng)
            m = passive_error(n, rng)
            ys = patterns(n)
            observed_map = cayley(n) @ m
            ws = [lft(observed_map, inv(inv(z)+y)) for y in ys]
            ws.append(lft(observed_map, z+np.eye(n)))
            zr, nr = six_recover(ys, ws)
            zsvd, _ = six_recover(ys, ws, method='svd')
            _, singular = homogeneous_frame(ys, ws[:5])
            held = .22 * np.eye(n) + .12 * ys[4]
            predicted = lft(nr, held)
            truth = lft(observed_map, inv(inv(z)+held))
            wrong_a = [lft(inv(cayley(n)), w) for w in ws[:2]]
            wrong = root_recover(wrong_a[0]-wrong_a[1], 1.)
            clean.append(dict(n=n, case=case, structured_Z_error=rel(zr,z),
                svd_Z_error=rel(zsvd,z), heldout_S_error=rel(predicted,truth),
                smax_measured=max(float(np.linalg.norm(w,2)) for w in ws),
                reciprocal_defect=max(rel(w,w.T) for w in ws),
                frame_gap=float(singular[-2]/singular[0]),
                frame_null_ratio=float(singular[-1]/singular[0]),
                two_state_wrong_model_Z_error=rel(wrong,z)))
    result['six_state_clean'] = clean

    z = passive_impedance(4,rng); d = passive_impedance(4,rng,.2); y = passive_impedance(4,rng,.5)
    zr, dr, yr = three_ratio(z,d,y)
    result['three_state_unknown_Y'] = dict(Z_error=rel(zr,z),D_error=rel(dr,d),Y_error=rel(yr,y))
    mismatch=[]
    delta=passive_impedance(4,rng,.1)
    for eps in (1e-4,1e-3,1e-2):
        a0=z+d; h1=z-inv(inv(z)+y); h2=z-inv(inv(z)+2*y+eps*delta)
        zz=inv(2*inv(h2)-inv(h1))
        prediction=.5*inv(y)@(eps*delta)@inv(y)
        mismatch.append(dict(epsilon=eps,Z_relative_bias=rel(zz,z),
                             first_order_relative_defect=rel(zz-z,prediction)))
    result['ratio_mismatch'] = mismatch

    # A lossy, reciprocal, nonnormal defective matrix (nilpotent N^2=0).
    nilpotent=np.array([[1j,1],[1,-1j]])
    zd=2*np.eye(2)+.3*nilpotent
    h=zd-inv(inv(zd)+1j*np.eye(2))
    result['defective_reactive'] = dict(Z_error=rel(root_recover(h,1j),zd),
        nilpotent_square_norm=float(np.linalg.norm(nilpotent@nilpotent)),
        min_dissipation=float(np.linalg.eigvalsh((zd+zd.conj().T)/2).min()))

    # Lossless passive counterexample: same two full observations, not just H.
    zz1,zz2=.5j,-1j; dd1,dd2=0j,1.5j; yy=1j
    obs1=[zz1+dd1,1/(1/zz1+yy)+dd1]
    obs2=[zz2+dd2,1/(1/zz2+yy)+dd2]
    result['lossless_reactive_ambiguity']={'max_observation_difference':float(max(abs(a-b) for a,b in zip(obs1,obs2))),
        'Z1':str(zz1),'Z2':str(zz2),'observations':[str(x) for x in obs1]}

    # General nonuniform strictly passive Y: two different strictly passive DUTs.
    yy=np.diag([.1+1j,.1-1j]); lam=1j; mu=(-1-1j)/2
    z0=np.diag([lam/yy[0,0],mu/yy[1,1]])
    ll=np.diag(np.sqrt(np.diag(yy))); theta=.12
    oo=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    tt=inv(ll)@oo@ll; z1=tt@z0@tt.T
    d0=np.eye(2); d1=d0+z0-z1
    a00=z0+d0; a01=inv(inv(z0)+yy)+d0
    a10=z1+d1; a11=inv(inv(z1)+yy)+d1
    result['general_Y_ambiguity'] = dict(Z_separation=rel(z1,z0),
        observation_difference=max(rel(a00,a10),rel(a01,a11)),
        min_Z0_Herm=float(np.linalg.eigvalsh((z0+z0.conj().T)/2).min()),
        min_Z1_Herm=float(np.linalg.eigvalsh((z1+z1.conj().T)/2).min()),
        min_D1_Herm=float(np.linalg.eigvalsh((d1+d1.conj().T)/2).min()))

    # Independent S-noise experiment on one 4-port model. No nonlinear refinement.
    n=4; z=passive_impedance(n,rng); m=passive_error(n,rng); ys=patterns(n)
    ss=cayley(n)@m
    ws=[lft(ss,inv(inv(z)+q)) for q in ys]+[lft(ss,z+np.eye(n))]
    noise=[]
    for sigma in (1e-6,1e-5,1e-4):
        errs=[]; unphysical=0
        for _ in range(100):
            noisy=[]
            for w in ws:
                e=(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))/np.sqrt(2)
                e=(e+e.T)/np.sqrt(2)
                noisy.append(w+sigma*e)
            zz,_=six_recover(ys,noisy)
            errs.append(rel(zz,z))
            unphysical+=int(np.linalg.eigvalsh((zz+zz.conj().T)/2).min()<0)
        noise.append(dict(complex_noise_scale=sigma,trials=100,median_Z_error=float(np.median(errs)),
                          p95_Z_error=float(np.percentile(errs,95)),nonpassive_estimates=unphysical))
    result['six_state_noise_initializer_only']=noise
    result['interpretation']='All reported clean errors validate equations only. Noise data are one fixed small network and are not universal performance estimates.'
    (out/'verification_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    # Exact local scalar gains in the additive impedance-difference noise model.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.logspace(-2,2,600)
    kr=(1+x)**2/(x*(2+x))
    ki=(1+x*x)/(x*np.sqrt(4+x*x))
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    ax.loglog(x,kr,label='Resistive shunt: x = g R',lw=2)
    ax.loglog(x,ki,label='Reactive shunt: x = |b| R',lw=2)
    ax.axhline(1,color='gray',ls='--',lw=1)
    ax.scatter([np.sqrt(2)],[np.sqrt(3)/2],zorder=4,color='#dc6637')
    ax.annotate('Reactive minimum: sqrt(3)/2\nat x = sqrt(2)',(np.sqrt(2),np.sqrt(3)/2),
                xytext=(3,.2),arrowprops={'arrowstyle':'->'},fontsize=9)
    ax.set(xlabel='Normalized shunt strength',ylabel='Local gain |dZ/dH|',ylim=(.15,100))
    ax.grid(which='both',alpha=.2);ax.legend(fontsize=9);fig.tight_layout()
    fig.savefig(out/'scalar_noise_gain.png',dpi=180);plt.close(fig)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('results'))
    run(parser.parse_args().out)
