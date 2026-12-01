"""Synthetic regression checks for the Stage 1 implementation."""

from pathlib import Path
from tempfile import TemporaryDirectory

from run_stage1 import ARMS, METHODS, alpha_for, execute

import numpy as np
from scipy.linalg import solve
from scipy.optimize import differential_evolution
from threadpoolctl import threadpool_limits

from baselines import _run_dbim, _run_fourier
from stage_model import CoarseTM, build_operator
from stage_updates import CIE, DBIM, CurrentSpace, cie_material, state_cost


def fixture():
    n, width, k = 8, 2.4, 2*np.pi
    tx = np.linspace(0, 2*np.pi, 7, endpoint=False)
    rx_angles = np.linspace(0, 2*np.pi, 11, endpoint=False)
    rx = 3 * np.column_stack((np.cos(rx_angles), np.sin(rx_angles)))
    return n, width, k, tx, rx


def validate_operator(rng, params):
    real_reference = CoarseTM(*params)
    original = build_operator(*params)
    virtual = build_operator(*params, alpha_rel=alpha_for(.60))
    assert np.array_equal(original.port, real_reference.port)
    assert np.array_equal(original.dense_green, real_reference.dense_green)
    assert np.array_equal(virtual.incident, real_reference.incident)
    assert np.linalg.norm(virtual.port - original.port) > .05 * np.linalg.norm(original.port)
    assert np.linalg.norm(virtual.dense_green - original.dense_green) > .05 * np.linalg.norm(original.dense_green)
    x = rng.uniform(.0, 2.0, size=original.size)
    x[::3] = 0
    dq = rng.standard_normal(original.size) + .3j * rng.standard_normal(original.size)
    for model in (original, virtual):
        q = (1 + .4j) * x
        values, current, field = model.forward(q)
        dense = solve(np.eye(model.size) - model.dense_green * q[None, :], model.incident)
        np.testing.assert_allclose(dense, field, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(model.G(current), model.dense_green @ current, atol=1e-11, rtol=1e-11)
        fd = (model.forward(q + 1e-6*dq)[0] - model.forward(q - 1e-6*dq)[0]) / 2e-6
        tangent = model.forward_tangent(q, dq, field=field)
        jac_tangent = model.jacobian(q, field=field) @ dq
        np.testing.assert_allclose(fd, tangent, atol=3e-8, rtol=3e-8)
        np.testing.assert_allclose(jac_tangent, tangent, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.zeros_like(values), model.forward(np.zeros_like(x))[0], atol=1e-14)
    return original


def validate_material(rng):
    count, sources = 12, 7
    draw = lambda: rng.standard_normal((count, sources)) + 1j * rng.standard_normal((count, sources))
    current, field = draw(), draw()
    weight = rng.uniform(.1, 3, sources)
    for beta in (0.5, 2.0, 8.0):
        for arm in ("selective", "free_complex"):
            gamma, upper = .6, 6.0
            readout = cie_material(current, field, weight, np.zeros(count, complex), beta, upper, arm, gamma)
            limits = [(0, upper)] + ([(0, upper*gamma)] if arm == "free_complex" else [])
            for i, x in enumerate(readout):
                def cost(args):
                    q = args[0]*(1+1j*gamma) if arm == "selective" else args[0]+1j*args[1]
                    return state_cost(np.array([q]), current[i:i+1], field[i:i+1], weight, beta)
                vec = [x.real] if arm == "selective" else [x.real, x.imag]
                numeric = differential_evolution(cost, limits, rng=rng, tol=1e-10, polish=True).fun
                assert cost(vec) <= numeric + 1e-9, (beta, arm, i, cost(vec), numeric)


def validate_parent(model, data):
    for method in ("cie_hard", "cie_soft"):
        with np.errstate(over="ignore"):
            original = _run_fourier(model, data, 6, method)["chi"]
        engine = CIE(data, 6, "no_loss", CurrentSpace(model, data, .10, method == "cie_soft"), model.incident)
        engine.start(np.zeros(model.size))
        engine.stage(model, 0.0, 5, 8.0)
        for step in range(1, 7):
            engine.step()
            np.testing.assert_allclose(engine.coordinate, original[step], rtol=1e-11, atol=1e-11)
    # Reset all model state and check the alternative, algebraically equivalent
    # primal normal equations against the parent's dual normal equations.
    original = _run_dbim(model, data, 6)["chi"]
    engine = DBIM(data, 6, "no_loss")
    engine.start(np.zeros(model.size))
    engine.stage(model, 0, 5, 8)
    for step in range(1, 7):
        engine.step()
        np.testing.assert_allclose(engine.coordinate, original[step], rtol=1e-10, atol=1e-10)


def validate_online(model, params, data):
    n, width, k, tx, rx = params
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        path = directory / "synthetic.npz"
        np.savez(path, observation_id="synthetic", n=n, width=width, k=k, tx_angles=tx,
                 rx_xy=rx, Y=data, noise_relative=.10)
        for method in METHODS:
            for arm in ARMS:
                stem, _, _ = execute((path, directory, method, arm, .22, .003, (.60, .15)))
                with np.load(directory / f"{stem}.npz") as run:
                    x = run["chi"]
                    q = run["chi_effective"]
                    gamma = run["dose"]
                    assert len(x) > 5 and gamma[-1] == 0
                    assert x.real.min() >= 0 and x.real.max() <= 6
                    if arm == "selective":
                        np.testing.assert_allclose(q.imag, gamma[:, None] * x.real)
                    if arm == "free_complex":
                        assert np.all(x.imag >= 0) and np.all(x.imag <= 6 * gamma[:, None])
                    else:
                        assert np.all(x.imag == 0)
                    pick = int(run["selected_audit_index"])
                    legal = run["audit_admissible"]
                    score = run["audit_misfit"]
                    assert legal[pick] and score[pick] == min(score[legal])
                    assert all((run["audit_cpu_s"][legal] <= .22) & (run["audit_state_defect"][legal] < 1e-8))
                    projected = run["audited_chi"][pick]
                    np.testing.assert_allclose(run["audited_Y"][pick], model.forward(projected)[0])
                    np.testing.assert_array_equal(x[run["audit_index"][pick]].real, projected)


def main():
    rng = np.random.default_rng(414922)
    with threadpool_limits(limits=1):
        params = fixture()
        model = validate_operator(rng, params)
        validate_material(rng)
        target = ((model.centers[:, 0] < .2) & (np.linalg.norm(model.centers, axis=1) < .9)).astype(float)
        data = model.forward(target)[0]
        validate_parent(model, data)
        validate_online(model, params, data)
    print("PASS complex disk operators, centered tangents, exact CIE block readouts, parent CIE, 15 online controls")


if __name__ == "__main__":
    main()
