"""Independent synthetic checks of blind inverse composition and budget bookkeeping."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np

from blind_inverse import (
    CHI_MAX, PREFIXES, InterfaceBackend, atomic_dump, choose_prefixes, model_configuration,
    run_lane, synthetic_inputs,
)
from research.base_polarization_20261202.coarse import Coarse
from research.subcell_interface_inversion_20261202.pulse_fft import PulseFFT


def relative(candidate, ref):
    return float(np.linalg.norm(candidate - ref) / max(np.linalg.norm(ref), 1e-100))


def geometry(nt=5, nr=9):
    theta = np.linspace(0.23, 2 * np.pi + 0.23, nt, endpoint=False)
    phi = np.linspace(0.17, 2 * np.pi + 0.17, nr, endpoint=False)
    xy = 2.3 * np.column_stack((np.cos(phi), np.sin(phi)))
    polar = np.column_stack((-np.sin(phi), np.cos(phi)))
    return theta, xy, polar


def pulse_check():
    rows = {}
    theta, xy, polar = geometry()
    rng = np.random.default_rng(27012026)
    for pol in ("TM", "TE"):
        n = 10
        args = (pol, n, 2.0, 2 * np.pi, theta, xy, polar)
        m = rng.uniform(0.25, 2.0, n**2)
        model = PulseFFT(*args)
        state = model.solve(m)
        tangent = model.tangent(state)
        dense = tangent.dense()
        old = Coarse(*args).forward(m, jac=True)
        direction = rng.normal(size=m.size)
        weight = rng.normal(size=state.y.shape) + 1j*rng.normal(size=state.y.shape)
        direction /= np.linalg.norm(direction)
        steps = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
        predicted = tangent.matvec(direction)
        errors = []
        for h in steps:
            fd = (model.forward(m+h*direction).y - model.forward(m-h*direction).y)/(2*h)
            errors.append(relative(fd, predicted))
        truth_dual = np.vdot(weight, tangent.matvec(direction)).real
        factored_dual = tangent.rmatvec(weight) @ direction
        item = dict(
            ports=relative(state.y, old.y), jacobian=relative(dense, old.jac),
            diagonal=relative(tangent.column_norm_squared(), np.sum(np.abs(dense)**2, axis=(0,1))),
            dual_gap=float(abs(truth_dual - factored_dual)),
            state_residual=state.residual,
        )
        assert max(item.values()) < 1e-8 and min(errors) < 1e-4, item
        item.update(steps=steps, finite_difference=errors)
        rows[pol] = item
    return rows


def pulse_stress():
    rows = {}
    theta, xy, polar = geometry(nt=12, nr=24)
    n = 64
    axis = (np.arange(n) + 0.5) / n - 0.5
    x, y = axis[None, :], axis[:, None]
    tilted = (x + 0.19*y > -0.32) & (x + 0.19*y < 0.23) & (y > -0.21) & (y < 0.045)
    slant = (x - 0.45*y > 0.03) & (x - 0.45*y < 0.21) & (y > 0.06) & (y < 0.31)
    vacancy = (x > -0.05) & (x < 0.11) & (y < -0.03)
    material = (6.1*(tilted & ~vacancy) + 5.7*slant).ravel()
    for pol in ("TM", "TE"):
        start = time.perf_counter()
        model = PulseFFT(pol, n, 2.0, 2*np.pi, theta, xy, polar)
        setup = time.perf_counter()
        state = model.solve(material)
        solved = time.perf_counter()
        derivative = model.tangent(state)
        finish = time.perf_counter()
        g = derivative.rmatvec(state.y)
        assert np.isfinite(g).all() and state.residual < 1e-8
        rows[pol] = dict(geometry_wall_s=setup-start, solve_wall_s=solved-setup,
                         tangent_wall_s=finish-solved, state_residual=state.residual,
                         contrast_max=float(material.max()), active_cells=int(np.count_nonzero(material)),
                         solver_counts=model.stats)
    return rows


def interface_check(configurations):
    """Compare the whole optimizer parameter Jacobian with independent port re-solves."""
    theta, xy, polar = geometry()
    rng = np.random.default_rng(19061226)
    n = 7
    y, x = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    phase = 0.50 + 0.25 * np.tanh(1.2*x + 1.7*y) + 0.012 * rng.normal(size=(n,n))
    steps = np.array([3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6])
    rows = []
    for name, config in configurations.items():
        for pol in ("TM", "TE"):
            data = dict(pol=pol, theta=theta, rx_xy=xy, rx_pol=polar, side=2.0, k=2*np.pi)
            settings = model_configuration(config, pol)
            kinds = ["subcell_aniso", "subcell_iso"] if pol == "TE" else ["subcell_aniso"]
            for kind in kinds:
                backend = InterfaceBackend(kind, n, data, settings)
                coord = np.linspace(-0.8, 0.8, backend.amp_n)
                xx, yy = np.meshgrid(coord, coord, indexing="xy")
                amplitude = 3.6 + 0.42*xx - 0.3*yy + 0.12*xx*yy
                q = np.r_[CHI_MAX * phase.ravel(), amplitude.ravel()]
                state = backend.solve(q)
                tangent = backend.tangent(state)
                target = 0.92 * state.y + 0.01j
                weight = state.y - target
                phase_only = np.r_[rng.normal(size=n*n), np.zeros(amplitude.size)]
                amp_only = np.r_[np.zeros(n*n), rng.normal(size=amplitude.size)]
                for label, v in [("geometry", phase_only), ("amplitude", amp_only),
                                 ("joint", phase_only + amp_only)]:
                    v /= np.linalg.norm(v)
                    gradient_prediction = float(tangent.rmatvec(weight) @ v)
                    port_prediction = tangent.matvec(v)
                    gradient_reference = float(np.vdot(weight, port_prediction).real)
                    errors, objective_errors = [], []
                    for step in steps:
                        left = backend.solve(q-step*v).y
                        right = backend.solve(q+step*v).y
                        fd = (right-left)/(2*step)
                        jd = (np.linalg.norm(right-target)**2 - np.linalg.norm(left-target)**2)/(4*step)
                        errors.append(relative(fd, port_prediction))
                        objective_errors.append(abs(jd-gradient_prediction)/max(abs(gradient_prediction), 1e-12))
                    assert min(errors) <= 1e-4 and min(objective_errors) <= 1e-4
                    assert abs(gradient_reference-gradient_prediction) <= 1e-12
                    rows.append(dict(
                        scheme=name, kind=kind, polarization=pol, direction=label,
                        refine=backend.interface.refine, order=backend.wave.order,
                        steps=steps.tolist(), port_relative_error=errors,
                        objective_direction_relative_error=objective_errors,
                        adjoint_pairing_absolute_error=abs(gradient_reference-gradient_prediction),
                    ))
    return rows


def prefix_check():
    # The second model scored better but completed only after 5 seconds wall.
    # The third was cheap but physically unqualified and cannot be selected.
    def audit(wall, cpu, train, valid=True):
        return dict(wall_s=wall, cpu_s=cpu, train_rel=train, physical_qualified=valid)
    entries = [audit(4.99, 3.2, .8), audit(5.01, 4.9, .5), audit(4.7, 4., .01, False)]
    select = choose_prefixes(entries, PREFIXES)
    assert select["wall"]["5.0"] == 0 and select["cpu"]["5.0"] == 1
    assert select["wall_and_cpu"]["5.0"] == 0 and select["wall"]["15.0"] == 1
    synthetic = next(synthetic_inputs())
    receipt, arrays = run_lane(synthetic, "pulse64_dbim", "constant", {},
                               prefixes=(1e-4, 2e-4, 3e-4), max_steps=2)
    assert receipt["stop"] == "wall_limit" and not receipt["audits"]
    assert not any(key.startswith("selected_") for key in arrays)
    assert receipt["total"]["wall_s"] > receipt["limits"]["wall_s"]
    return dict(primary="wall", selected=select, forced_timeout=receipt)


def verify_smoke(root):
    rows = []
    for path in sorted(root.glob("*/*.json")):
        item = json.loads(path.read_text())
        npz = path.with_suffix(".npz")
        assert sha256(npz.read_bytes()).hexdigest() == item["arrays_sha256"]
        assert item["synthetic"] and item["observation_sha256"] is None and item["gate_sha256"] is None
        prediction_verified = 0
        with np.load(npz, allow_pickle=False) as archive:
            observed = archive["training_y"]
            assert len(archive["audit_parameters"]) == len(item["audits"])
            for rule, selections in item["choices"].items():
                for cutoff, index in selections.items():
                    if index is None:
                        continue
                    budget = float(cutoff)
                    audit = item["audits"][index]
                    for name in ("wall", "cpu"):
                        if rule in (name, "wall_and_cpu"):
                            assert audit[name + "_s"] <= budget
                    p = f"selected_{rule}_{budget:g}s_"
                    assert np.array_equal(archive[p+"parameters"], archive["audit_parameters"][index])
                    prediction = archive[p+"training_prediction"]
                    assert np.array_equal(prediction, archive["audit_predictions"][index])
                    assert abs(relative(prediction, observed) - audit["train_rel"]) < 1e-12
                    prediction_verified += 1
            if item["physical_kind"].startswith("subcell"):
                phi, amp = archive["initial_phi"], archive["initial_amplitude"]
                assert np.max(abs(phi * amp - archive["initial_mean_chi"])) < 1e-13
        if item["arm"] == "pulse64_dbim":
            assert item["completed_iterations"] >= 1 and item["stats"]["exact_tangents"] >= 1
        rows.append(dict(id=item["id"], arm=item["arm"], start=item["start"],
                         completed_iterations=item["completed_iterations"],
                         qualified_audits=sum(a["physical_qualified"] for a in item["audits"]),
                         verified_predictions=prediction_verified, stop=item["stop"]))
    if len(rows) != 22:
        raise ValueError(f"Expected all 22 synthetic lanes, got {len(rows)}")
    return rows


def full_width_smoke(config, out):
    """Use legal-size unrelated TE array to qualify actual 45-second execution."""
    theta, xy, polar = geometry(nt=12, nr=24)
    pol = "TE"
    n = 46
    axis = (np.arange(n) + 0.5) * 2.0 / n - 1.0
    x, y = axis[None, :], axis[:, None]
    m = (1.7*np.exp(-((x+0.24)**2 + (1.4*y+0.15)**2)/0.12)
         + 0.9*np.exp(-(((x-0.43)-0.4*(y-0.33))**2 + 1.3*(y-0.33)**2)/0.07))
    source = PulseFFT(pol, n, 2.0, 2*np.pi, theta, xy, polar)
    state = source.solve(m)
    assert state.residual < 1e-8
    rng = np.random.default_rng(24121958)
    noise = rng.normal(size=state.y.shape) + 1j*rng.normal(size=state.y.shape)
    noise *= 0.05 * np.linalg.norm(state.y) / np.linalg.norm(noise)
    data = dict(id="synthetic_TE_full_width", pol=pol, y=state.y+noise, theta=theta,
                rx_xy=xy, rx_pol=polar, k=2*np.pi, side=2.0, relative_noise=0.05)
    summaries = []
    for style in ("constant", "born"):
        for kind in ("aniso", "iso"):
            method = f"subcell32_{kind}_dbim"
            item, arrays = run_lane(data, method, style, config, max_steps=2)
            item["synthetic"] = True
            atomic_dump(out / f"{method}__{style}.json", item, arrays)
            qualifying = [a for a in item["audits"]
                          if a["wall_s"] <= 45 and a["physical_qualified"] and a["iteration"] > 0]
            summary = dict(arm=method, start=style, iterations=item["completed_iterations"],
                           stopped=item["stop"], final_wall_s=item["total"]["wall_s"],
                           audited_updates=len(qualifying))
            summaries.append(summary)
            print(summary, flush=True)
    return dict(all_lanes_audited_update=all(s["audited_updates"] > 0 for s in summaries),
                rows=summaries, shape=list(state.y.shape), reference_residual=state.residual)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--full-width", type=Path)
    args = parser.parse_args()
    start = time.perf_counter(), time.process_time()
    configs = {"local_default": {"refine": 1, "order": 1},
               "moment_refinement": {"refine": 2, "order": 2, "wave_options": {"moments": 2}}}
    if args.config is not None:
        configs["frozen"] = json.loads(args.config.read_text())
    if args.full_width is not None:
        if args.config is None:
            parser.error("Provide the selected configuration to validate in a full-width smoke")
        result = dict(synthetic_only=True, full_width=full_width_smoke(configs["frozen"], args.full_width))
    else:
        if args.smoke is None:
            parser.error("Provide the synthetic smoke directory")
        result = dict(
            synthetic_only=True, pulse_dense_equivalence=pulse_check(), pulse_stress=pulse_stress(),
            interface=interface_check(configs), prefix=prefix_check(), verified_smoke=verify_smoke(args.smoke),
        )
    result["runtime"] = dict(wall_s=time.perf_counter()-start[0], cpu_s=time.process_time()-start[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
