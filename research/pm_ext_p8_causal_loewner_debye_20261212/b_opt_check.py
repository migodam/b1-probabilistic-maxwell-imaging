"""Independent direction check of the inversion residual and whole regularized cost."""
from b_fit import N, FREQ, IX, GRID, R, RUN, Fixture, contract, evaluate, model
import numpy as np
from scipy import sparse


def main():
    with np.load(RUN / 'legal' / 'design.npz') as design:
        gamma = design['gamma']
    fixtures = [Fixture(N, f) for f in FREQ[:4]]
    sigma = contract.acquisition_times(70)['coded']['thermal_sigma']
    empty = np.asarray([contract.coded(f.background_S, gamma[i]) for i, f in enumerate(fixtures)])
    rng = np.random.default_rng(199)
    results = []
    for kind, ids in (('debye', range(4)), ('const', range(4)), ('ind', [3])):
        c, _, _ = model(kind, ids)
        shape = np.exp(-10 * np.sum(GRID[IX]**2, axis=1))
        x = np.outer(np.ones(c.shape[1]) * .2, shape).ravel() + .03
        h = rng.standard_normal(x.shape) * .06
        delta = .02
        center, plus, minus = (evaluate(x + sign*delta*h, c, ids, fixtures, gamma, empty,
                                       sigma, {}, dict(audits=[])) for sign in (0, 1, -1))
        fd = (plus['r'] - minus['r']) / (2*delta)
        analytical = center['J'] @ h
        reg = sparse.kron((c.conj().T @ c).real, R)
        g = 2 * center['r'] @ analytical + 2 * (reg @ x) @ h
        fd_cost = (plus['cost'] - minus['cost']) / (2*delta)
        err = float(np.linalg.norm(fd - analytical) / np.linalg.norm(fd))
        obj_err = float(abs(g / fd_cost - 1.))
        if not max(err, obj_err) < 5e-4:
            raise ArithmeticError(f"{kind} directional derivatives {err}, {obj_err}")
        results.append(dict(method=kind, frequency_indices=list(ids),
                            relative_residual_direction_error=err, relative_cost_direction_error=obj_err))
    contract.write_json(RUN / 'trace' / 'optimizer_check.json', results)
    print(results)


if __name__ == '__main__':
    main()
