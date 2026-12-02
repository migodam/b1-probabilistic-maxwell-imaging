"""Independently replay EM IR-WRI physical scores, basin prefixes and fixed points."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits


STUDY = Path(__file__).resolve().parents[1]
PARENT = STUDY.parents[1] / "operator_fixedpoint_isp_20261202"
sys.path.insert(0, str(STUDY))
from irwri_pixel import MaterialTerm, Wavefield, differences_adjoint, material_step
from pde_open import OpenHelmholtz


def norm(x):
    return float(np.linalg.norm(x))


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def total_field_replay(online, offline, material):
    """Solve the total-field VIE on the occupied support for all fresh source columns."""
    active = np.flatnonzero(material)
    if active.size == 0:
        return np.zeros_like(offline["Y"]), np.zeros_like(online["Y"]), 0.
    y, x = np.unravel_index(active, tuple(online["shape"]))
    kernel = online["kernel0"]
    ydiff = (y[:, None] - y) % kernel.shape[0]
    xdiff = (x[:, None] - x) % kernel.shape[1]
    chi = (1 + 1j * float(online["loss"])) * material[active]
    system = np.eye(active.size) - kernel[ydiff, xdiff] * chi[None, :]
    incident = np.hstack((offline["B"][active], online["B"][active]))
    field = lu_solve(lu_factor(system, check_finite=False), incident, check_finite=False)
    residual = norm(system @ field - incident) / norm(incident)
    current = chi[:, None] * field
    split = offline["B"].shape[1]
    return offline["S"][:, active] @ current[:, :split], online["S"][:, active] @ current[:, split:], residual


def gate1(data_dir):
    folder = STUDY / "gate1"
    roster = {c["id"]: c for c in json.loads((data_dir / "manifest.json").read_text())["cases"]}
    source_rows = csv_rows(folder / "scoring" / "metrics.csv")
    published = {(r["case"], r["arm"], r["band"]): r for r in source_rows if r["endpoint"] == "selected"}
    maximum = Counter()
    checked = Counter()
    folds = ("source_only", "receiver_only", "double", "train")
    for case_dir in sorted((folder / "runs").iterdir()):
        case = case_dir.name
        spec = roster[case]
        for path in sorted(case_dir.glob("*.npz")):
            outcome = arrays(path)
            material = outcome["selected_m"]
            paid = np.flatnonzero(outcome["paid_wall"] <= spec["wall_cap_s"])
            choice = paid[np.argmin(outcome["paid_fit"][paid])]
            np.testing.assert_array_equal(material, outcome["paid_m"][choice])
            checked["paid_selected"] += 1
            aggregate = {fold: np.zeros(2) for fold in folds}
            training = []
            for band in spec["bands"]:
                filename = f"{case}--{band}.npz"
                online = arrays(data_dir / "online" / filename)
                offline = arrays(data_dir / "offline" / filename)
                row = published[case, path.stem, band]
                if "material" in offline:
                    truth = offline["material"].ravel()
                    error = material - truth
                    background = offline["background"].ravel()
                    material_l2 = norm(error) / norm(truth)
                    background_rms = norm(error[background]) / np.sqrt(background.sum())
                    for key, value in (("relative_l2", material_l2), ("background_rms", background_rms)):
                        maximum[key] = max(maximum[key], abs(value - float(row[key])))
                    checked["synthetic_materials"] += 1
                predicted, train_predicted, backward = total_field_replay(online, offline, material)
                maximum["total_field_backward"] = max(maximum["total_field_backward"], backward)
                for fold in folds:
                    pred, actual, mask = ((train_predicted, online["Y"], online["mask"])
                                          if fold == "train" else (predicted, offline["Y"], offline[fold]))
                    difference = (pred - actual)[mask]
                    energy = np.array([np.vdot(difference, difference).real,
                                       np.vdot(actual[mask], actual[mask]).real])
                    relative = np.sqrt(energy[0] / energy[1])
                    maximum[fold] = max(maximum[fold], abs(relative - float(row[fold])))
                    aggregate[fold] += energy
                    if fold == "train":
                        training.append(relative**2)
                checked["band_replays"] += 1
            report = published[case, path.stem, "pooled"]
            for fold, energy in aggregate.items():
                relative = np.sqrt(energy[0] / energy[1])
                maximum[fold] = max(maximum[fold], abs(relative - float(report[fold])))
            maximum["online_paid_sse"] = max(maximum["online_paid_sse"],
                                             abs(np.mean(training) - outcome["paid_fit"][choice]))
    assert max(maximum[fold] for fold in folds) < 1e-11
    assert maximum["online_paid_sse"] < 2e-7
    return {"counts": dict(checked), "maximum_difference_or_backward": dict(maximum)}


def basin(parent):
    sys.path.insert(0, str(parent / "basin"))
    from analytic import cylinder, slab

    result = {}
    for name, case in (("slab", slab()), ("cylinder", cylinder())):
        folder = STUDY / "basin" / name
        valid, success, no_truth = Counter(), Counter(), Counter()
        worst_port_discrepancy = 0.
        with np.load(folder / "audits.npz") as traces, np.load(folder / "selected_ports.npz") as saved:
            observed = saved["observation"]
            for row in csv_rows(folder / "metrics.csv"):
                arm = row["arm"]
                key = f'{arm}_{row["i"]}_{row["j"]}'
                history = traces[key]
                eligible = history[history[:, 0] <= .2]
                selected = eligible[np.argmin(eligible[:, 2]), 3:]
                np.testing.assert_array_equal(selected, [float(row["wall_2_core"]), float(row["wall_2_shell"])])
                physical = case.reference(selected)
                worst_port_discrepancy = max(worst_port_discrepancy, norm(physical - saved[key][1]) / norm(observed))
                distance = norm((selected - case.truth) * np.sqrt(case.volume)) / norm(case.truth * np.sqrt(case.volume))
                strict = (norm(physical - observed) / norm(observed) <= 1e-7 and distance <= 1e-5)
                valid[arm] += 1
                success[arm] += int(strict)
                no_truth[arm] += int(strict and row["truth_seed"] == "False")
        assert all(v == 169 for v in valid.values()) and worst_port_discrepancy < 1e-12
        result[name] = {"total": dict(valid), "strict": dict(success), "excluding_truth_seed": dict(no_truth),
                        "maximum_continuous_port_recompute_difference": worst_port_discrepancy}
    return result


def gate0():
    folder = STUDY / "gate0_forward"
    count, below = Counter(), Counter()
    difference = 0.
    for row in csv_rows(folder / "summary.csv"):
        with np.load((folder / "raw" / row["raw_receipt"]).with_suffix(".npz")) as z:
            ref, pred = z["y_vie"], z["y_pde"]
            def relative(mask):
                return norm((pred - ref)[mask]) / norm(ref[mask])
            all_ports = relative(z["y_mask"])
            fold = max(relative(z[key]) for key in ("train_mask", "source_only", "receiver_only",
                                                     "double", "joint_physical") if key in z and z[key].any())
            difference = max(difference, abs(float(row["port_relative"]) - all_ports),
                             abs(float(row["max_fold_relative"]) - fold))
            count[row["variant"]] += 1
            below[row["variant"]] += int(fold < .01)
    assert difference < 1e-12
    return {"rows": dict(count), "max_fold_below_1pct": dict(below), "max_score_difference": difference}


def fixed_point_arrays(data_dir):
    result = {}
    for scope in ("gate0_truth", "gate0_truth_calibrated"):
        by_case = {}
        for path in sorted((STUDY / scope).glob("*.json")):
            receipt = json.loads(path.read_text())
            z = arrays(path.with_suffix(".npz"))
            truth = z["truth"]
            options = {"source_calibration": "frozen_air"} if scope.endswith("calibrated") else {}
            online = arrays(data_dir / "online" / f'{receipt["case"]}--{receipt["band"]}.npz')
            model = OpenHelmholtz(online, mode="huygens", refinement=1, **options)
            total = model.sample @ z["baseline_pde_total_on_native"]
            source_scale = norm(model.mass @ (model.grid_material(truth)[:, None] * total))
            max_error = 0.
            for row in receipt["outer_steps"]:
                prefix = row["observation"] + ("_tv" if row["tv"] else "_unregularized")
                m = z[prefix][row["step"]]
                max_error = max(max_error, abs(norm(m-truth)/norm(truth) - row["material_relative"]))
                if row["step"] == len(z[prefix]) - 1:
                    relative = norm(z[prefix + "_final_dual"]) / source_scale
                    max_error = max(max_error, abs(relative - row["dual_relative_on_true_source"]))
            pde_error = norm(z["pde_self_ports"]-z["original_vie_ports"]) / norm(z["original_vie_ports"])
            max_error = max(max_error, abs(pde_error - receipt["pde_vie_port_at_true_material"]))
            assert max_error < 1e-12
            by_case[path.stem] = {"checked_steps": len(receipt["outer_steps"]),
                                  "maximum_archive_difference": max_error, "PDE_vs_VIE_ports": pde_error}
        result[scope] = by_case
    return result


def zero_material_path(data_dir):
    output = {}
    for case in ("closed_shell__full", "closed_shell_null__full"):
        filename = case + "--single.npz"
        data = arrays(data_dir / "online" / filename)
        material_truth = arrays(data_dir / "offline" / filename)
        model = OpenHelmholtz(data, mode="huygens", refinement=1)
        setup = Wavefield(model, data["Y"], data["mask"])
        receivers = setup.active_rx
        factor = splu(model.A0.tocsc())
        z = factor.solve(setup.p_star[:, receivers].toarray(), trans="H")
        gram = z.conj().T @ z
        strength = 1 / gram.diagonal().real.mean()
        groups = []
        for pattern, sources in setup.groups.items():
            if pattern:
                rows = np.asarray(pattern)
                eigen, basis = np.linalg.eigh(gram[np.ix_(rows, rows)])
                coefficients = basis.conj().T @ data["Y"][np.ix_(receivers[rows], sources)]
                groups.append((rows, sources, eigen, basis, coefficients))
        term = MaterialTerm(model)
        zero = np.zeros(np.prod(data["shape"]))
        dual = np.zeros_like(model.incident)
        receipt = json.loads((STUDY / "gate1/runs" / case / "irwri_tv.json").read_text())
        measured = [r["relaxed_port_relative"] for r in receipt["history"] if r.get("event") == "pde_wave"]
        target_pixels = material_truth["interior"].ravel().astype(bool)
        in_grid = model.sample.getnnz(axis=1) > 0
        in_target = model.sample @ target_pixels.astype(float) > .5
        rows = []
        for k in range(len(measured)):
            source = np.zeros_like(dual)
            for indices, shots, eigen, basis, coefficients in groups:
                spectral = (strength*eigen / (1+strength*eigen))**k / (eigen+1/strength)
                source[:, shots] = z[:, indices] @ basis @ (spectral[:, None] * coefficients)
            scattered = factor.solve(source)
            term.bind(model.incident + scattered, source-dual, 1/(strength * setup.scale))
            gradient = term.gradient(zero)
            relaxed = norm((model.P @ scattered - data["Y"])[setup.mask]) / np.sqrt(setup.scale)
            rows.append({"step": k + 1, "min_gradient": float(gradient.min()), "max_gradient": float(gradient.max()),
                         "negative_gradients": int((gradient < 0).sum()), "relaxed_port": relaxed,
                         "difference_vs_online": abs(relaxed - measured[k])})
            if k == 0:
                rows[-1].update(source_power_in_material_grid=(norm(source[in_grid])/norm(source))**2,
                                source_power_in_true_target=(norm(source[in_target])/norm(source))**2)
            dual -= source
        assert len(rows) == 32 and min(q["min_gradient"] for q in rows) > 0
        assert max(q["difference_vs_online"] for q in rows) < 1e-12
        output[case] = rows
    return output


def tv_material():
    shape = (4, 4)
    q = .65 * np.eye(16)
    dx, dy = np.zeros_like(q), np.zeros_like(q)
    for i, j in np.ndindex(shape):
        t = 4*i+j
        if j < 3:
            dx[t, t], dx[t, t+1] = -1., 1.
            q[t, t+1] = q[t+1, t] = .0875
        if i < 3:
            dy[t, t], dy[t, t+4] = -1., 1.
            q[t, t+4] = q[t+4, t] = .0875
    rng = np.random.default_rng(20261203)
    field = rng.normal(size=(16, 3)) + 1j*rng.normal(size=(16, 3))
    optimum = .2 + 1.5*rng.random(16)
    alpha, loss = .06, 1+.02j
    magnitude = np.hypot(dx @ optimum, dy @ optimum)
    magnitude[magnitude == 0] = 1.
    subgradient = alpha*(dx.T @ ((dx @ optimum)/magnitude) + dy.T @ ((dy @ optimum)/magnitude))
    b = np.vstack([q @ np.diag(loss*source) for source in field.T])
    hessian = np.real(b.conj().T @ b)
    target = b @ (optimum + np.linalg.solve(hessian, subgradient))
    model = SimpleNamespace(sample=sparse.eye(16, format="csr"), mass=sparse.csr_matrix(q), z=loss, loss=.02)
    term = MaterialTerm(model)
    bound = term.bind(field, target.reshape(3, 16).T, 1.)
    test = rng.normal(size=16)
    horizontal, vertical = rng.normal(size=shape), rng.normal(size=shape)
    result = {"H_min_max": np.linalg.eigvalsh(hessian)[[0, -1]].tolist(), "L_bound": float(bound.max()),
              "gradient_KKT_inf": float(np.max(abs(term.gradient(optimum) + subgradient))),
              "hessian_action_error_inf": float(np.max(abs(term.gradient(test)-term.gradient(np.zeros(16))-hessian@test))),
              "difference_adjoint_error_inf": float(np.max(abs(differences_adjoint(horizontal, vertical)
                                                      - dx.T@horizontal.ravel() - dy.T@vertical.ravel())))}
    def objective(m):
        return .5 * norm(b@m-target)**2 + alpha*np.hypot(dx@m, dy@m).sum()
    for budget in (48, 2000):
        estimate, info = material_step(np.zeros(16), np.full(16, 2.), shape, [term], bound, alpha,
                                       SimpleNamespace(check=lambda: None), steps=budget)
        result[str(budget)] = {"steps": info["material_inner_steps"], "material_error_max": float(max(abs(estimate-optimum))),
                               "objective_error": objective(estimate) - objective(optimum)}
    assert result["gradient_KKT_inf"] < 1e-12 and result["2000"]["material_error_max"] < 1e-9
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Parent study providing original analytic model and data")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("astra_independent.json"))
    args = parser.parse_args()
    data_dir = args.parent / "gate1" / "data"
    with threadpool_limits(limits=1):
        result = {"basin": basin(args.parent), "forward": gate0(), "known_material": fixed_point_arrays(data_dir),
                  "primary": gate1(data_dir), "zero_material": zero_material_path(data_dir), "convex_material": tv_material()}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
