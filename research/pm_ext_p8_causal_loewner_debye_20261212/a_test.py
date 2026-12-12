"""Numerical mechanism checks, independent of the 12 load labels."""
import json
import numpy as np
from pathlib import Path
from scipy.linalg import block_diag
import a_vf as vf


def test():
    rng = np.random.default_rng(121208)
    poles = np.array([-2., -.026+2.4j, -1.7+.65j])
    f = np.linspace(.5, 4, 141)
    s = 1j*f
    c = rng.normal(size=(8, 3))
    c[0] += 2
    a, b = vf.state(poles)
    phi = vf.basis(s, poles)
    y = phi @ c
    M = vf.matrices(c, 2)
    X = vf.matrices(y, 2)
    A = np.kron(a, np.eye(2))
    B = np.kron(b[:, None], np.eye(2))
    C = np.hstack(M[3:] * vf.state_weights(poles)[:, None, None])
    direct = np.stack([M[0]+z*M[1]+M[2]/z+C@np.linalg.solve(z*np.eye(len(A))-A,B) for z in s])
    realization = np.max(abs(direct-X))
    assert realization < 1e-11
    R = rng.normal(size=(len(f), 6, 6))
    dy = vf.design(phi, R) @ c.ravel()
    stacked = np.einsum("fij,fj->fi", R, np.c_[y.real, y.imag]).ravel()
    fisher = np.max(abs(dy - stacked))
    assert fisher < 1e-11
    v = rng.normal(size=5)
    x = vf.encode(poles)
    fun = lambda h: vf.basis(s, vf.decode(x+h*v, poles.imag > 0)) @ c
    h = 1e-7
    fd = (fun(h)-fun(-h))/(2*h)
    tangent = vf.pole_tangent(s, poles, c) @ v
    error = np.linalg.norm(tangent-fd)/np.linalg.norm(fd)
    assert error < 1e-6
    # Signed narrow pole centered halfway between the samples.
    g, b = 1e-4, 2.2125
    p = np.array([-g+1j*b])
    c = np.array([[1.], [1e-3], [1e-3], [-2*g], [0.]])
    before = vf.audit(p, c, 1)[0]
    zero, _ = vf.crossing(p, vf.matrices(c, 1))
    sampled = np.min((vf.basis(s,p)@c).real)
    exact = (vf.basis(np.array([1j*b]), p)@c).real.item()
    assert sampled > .999 and exact < -.99 and len(zero) == 2 and not before["certified"]
    repaired, after = vf.repair(p, c, 1, np.eye(len(c)))
    assert after["certified"] and (vf.basis(np.array([1j*b]), p)@repaired).real.item() > 0
    # A strictly passive invisible positive resonance in normalized admittance.
    width = 1e-7
    p = np.array([-width+1j*b])
    c = np.array([[1.], [0.], [0.], [width], [0.]])
    max_seen = np.max(abs(vf.basis(s,p)@c-1))
    hidden = abs((vf.basis(np.array([1j*b]),p)@c).item()-1)
    assert max_seen < 1e-5 and hidden > .99
    return dict(max_abs_realization=realization, max_abs_fisher_design=fisher,
                rel_pole_tangent=error, center_ghz=b,
                active_pole=dict(width_ghz=g, grid_min_re=sampled, center_re=exact,
                                 crossing_margin=1e-6, roots_ghz=zero.tolist(),
                                 before=before, after=after),
                passive_pole=dict(width_ghz=width, max_abs_observed_delta=max_seen,
                                  center_abs_delta=hidden))


if __name__ == "__main__":
    out = json.dumps(test(), indent=2, allow_nan=False)
    print(out)
    (Path(__file__).resolve().parent/"evidence"/"a_checks.json").write_text(out+"\n")
