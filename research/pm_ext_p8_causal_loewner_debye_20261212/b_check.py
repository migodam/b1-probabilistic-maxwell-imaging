"""Independent synthetic checks on the P8 Debye tangent and acquisition.

No inverse result, target labels, or withheld measurements enter the tangent test.
The second part only verifies internal consistency of the generated data.
"""
import json
import os
from time import perf_counter, process_time
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from b_model import BASE, TAU, EPS0, FREQ, CASES, HERE, RUN, Fixture, debye, contract


def relative(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def check_tangent(f, gamma):
    """Perturb an independent smooth lossy profile on a compact region."""
    model = Fixture(12, f, held=True)
    x, y, z = model.points.T
    q = np.maximum(1 - 7.5*(x*x + 1.2*y*y + .95*z*z), 0)
    theta = np.array([BASE + 2*q, 15*q, .42*q])
    chi = debye(theta, f) / BASE - 1
    s, ds, cache, res = model.evaluate(chi, jac=True)
    ss, dss, _, _ = model.evaluate(chi, jac=True, cache=cache)
    np.testing.assert_array_equal(s, ss)
    np.testing.assert_array_equal(ds, dss)
    assert model.ledger["forward_solve_rhs"] == 18
    st = s[:16, :16]
    active = contract.ACTIVE
    passive = np.setdiff1d(np.arange(16), active)
    aa = np.ix_(active, active)
    selected, dselected, _, matched_res = model.evaluate(chi, jac=True, selected=active)
    _, jnet = contract.coded(st, gamma, derivative=True)
    jraw = jnet @ ds[contract.UPPER]
    excitation = contract.load_transfer(st, active, gamma)
    omega = 2*np.pi*1e9*f
    factors = np.array([1., 1/(1-1j*omega*TAU), 1j/(omega*EPS0)]) / BASE
    experiments = []
    for d, scale in enumerate([6., 9., .70]):
        profile = scale*q*(.7 + np.cos(7*x + 3*y + 2*d*z))
        direction = np.zeros_like(theta)
        direction[d] = profile
        dchi = factors[d] * profile
        du = jraw @ dchi
        ds_dir = ds @ dchi
        dst = ds_dir[:16, :16]
        # Explicit incident-wave derivative for two open-circuit receiver rows.
        dt_rhs = gamma[:, :, None] * (dst[passive] @ excitation)
        lhs = np.eye(len(passive)) - gamma[:, :, None] * st[np.ix_(passive, passive)]
        dt = np.linalg.solve(lhs, dt_rhs)
        dh = ds_dir[16:, :16] @ excitation + s[16:, passive] @ dt
        # At active terminals reciprocity also gives T^T dS T.
        du_direct = contract.take_upper(excitation.transpose(0, 2, 1) @ dst @ excitation)
        steps = []
        for step in (.03, .01, .003):
            w, h = [], []
            for sign in (1., -1.):
                change = debye(theta + sign * step * direction, f) / BASE - 1
                trial, _, _, _ = model.evaluate(change)
                w.append(contract.take_upper(contract.coded(trial[:16, :16], gamma)))
                h.append(contract.held_probe_response(trial, gamma))
            dw_fd = (w[0] - w[1]) / (2*step)
            dh_fd = (h[0] - h[1]) / (2*step)
            steps.append(dict(step=step, coded_fd_rel=relative(dw_fd, du), probe_fd_rel=relative(dh_fd, dh)))
        experiments.append(dict(parameter=("eps_inf", "delta_eps", "sigma_s")[d],
                                scale=scale, direct_vs_packed=relative(du_direct, du), differences=steps))
    return dict(frequency_ghz=f, open_res=res, matched_res=matched_res,
                matched_vs_open_s=relative(selected[:, active], s[:, active]),
                matched_vs_open_ds=relative(dselected[aa], ds[aa]),
                experiments=experiments, ledger=dict(model.ledger))


def parent_check():
    """Regress the adapter against the untouched 3 GHz parent solver.

    For the parent's special loss law, chi=alpha*x and the tangent in
    its original coordinates is alpha times the new holomorphic tangent.
    """
    from b_model import ParentFixture
    parent, model = ParentFixture(12, 3., held=True), Fixture(12, 3., held=True)
    x = np.exp(-30 * np.sum(parent.points**2, axis=1))
    x[x < .05] = 0
    s, ds, _, _ = parent.evaluate(x, jac=True)
    v, dv, _, _ = model.evaluate(parent.alpha * x, jac=True)
    metrics = dict(s_relative=relative(v, s), ds_relative=relative(dv * parent.alpha, ds))
    assert max(metrics.values()) < 1e-6
    return metrics


def acquisition_check(case, codes):
    from acquire import thermal
    with np.load(RUN / "legal" / f"{case}.npz") as legal, np.load(RUN / "vault" / f"{case}.npz") as vault:
        assert set(legal.files) == {"coded_70", "coded_sigma_70"}
        assert vault["theta24"].shape == (3, 24, 24, 24)
        assert vault["theta12"].shape == (3, 12, 12, 12)
        projected = vault["theta24"].reshape(3,12,2,12,2,12,2).mean(axis=(2,4,6))
        np.testing.assert_allclose(projected, vault["theta12"], atol=1e-14)
        rng = np.random.default_rng(812120 + CASES.index(case))
        tol = rng.uniform(.995, 1.005, (12, 3, 3))
        np.testing.assert_array_equal(vault["tolerance"], tol)
        for key in ("coded", "h1", "h2"):
            clean = vault[key + "_clean"]
            obs = legal if key == "coded" else vault
            raw = clean + obs[key + "_sigma_70"] * thermal(rng, clean.shape, symmetric=key != "h1")
            np.testing.assert_allclose(obs[key + "_70"], raw, atol=2e-15, rtol=0)
        replay = []
        for tag in ("fine", "coarse"):
            for i, f in enumerate(FREQ):
                gamma = contract.load_states(codes, f, tol)
                s = vault[tag + "_s"][i]
                w = contract.coded(s[:16, :16], gamma)
                if i < 4:
                    h = contract.held_probe_response(s, gamma)
                    replay.append(relative(h, vault["h1_clean" if tag == "fine" else "coarse_h1"][i]))
                    replay.append(relative(w, vault["coded_clean" if tag == "fine" else "coarse_coded"][i]))
                else:
                    replay.append(relative(w, vault["h2_clean" if tag == "fine" else "coarse_h2"]))
        assert max(replay) < 1e-12
    metadata = json.loads((RUN / "vault" / f"{case}_audit.json").read_text())
    results = dict(case=case, time_s=metadata["seconds"], cpu_s=metadata["cpu_seconds"],
                   max_replay_relative=max(replay), replay_blocks=len(replay))
    for key in ("fine", "projected"):
        rows = [row[key] for row in metadata["solver"]]
        assert len(rows) == 5
        results[key] = dict(max_res=max(r["max_original_residual"] for r in rows),
                            max_reciprocity=max(r["impedance_reciprocity"] for r in rows),
                            max_s16=max(r["main_spectral_norm_s"] for r in rows),
                            min_hermitian_z16=min(r["main_min_hermitian_z"] for r in rows),
                            rhs=sum(r["ledger"]["forward_solve_rhs"] for r in rows))
        assert results[key]["max_res"] <= 3e-6 and results[key]["max_s16"] <= 1+1e-6
    return results


def main():
    wall, cpu = perf_counter(), process_time()
    with np.load(RUN / "legal/design.npz") as design:
        gamma, codes = design["gamma"], design["codes"]
    rows = [check_tangent(f, gamma[i]) for i, f in enumerate(FREQ)]
    experiments = [p for row in rows for p in row["experiments"]]
    summary = {k: max(r[k] for r in rows) for k in ("open_res","matched_res","matched_vs_open_s","matched_vs_open_ds")}
    summary["max_direct_vs_packed"] = max(p["direct_vs_packed"] for p in experiments)
    summary["step"] = .01
    for key in ("coded_fd_rel", "probe_fd_rel"):
        summary["max_" + key] = max(p["differences"][1][key] for p in experiments)
    acquisition = [acquisition_check(case, codes) for case in CASES]
    report = dict(summary=summary, checks=rows, acquisition=acquisition, parent=parent_check(),
                  seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu)
    contract.write_json(HERE / "evidence/b_check.json", report)
    print(json.dumps(dict(summary=summary, acquisition=acquisition), indent=2))
    assert max(summary["max_coded_fd_rel"], summary["max_probe_fd_rel"]) < 2e-3
    assert max(summary["matched_vs_open_s"], summary["matched_vs_open_ds"],
               summary["max_direct_vs_packed"]) < 1e-5


if __name__ == "__main__":
    main()
