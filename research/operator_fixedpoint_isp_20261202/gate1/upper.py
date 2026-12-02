"""Offline recoverability controls. Run and seal before online comparisons."""
import argparse
import csv
import json
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from exact import Ports, norm2
from prepare import DATA, DIR3, HERE, load


def perturbed_restart(arrays, truth, deadline):
    op = Ports(arrays)
    m_true = np.clip(truth["material"].ravel(), 0, op.upper)
    seed = .9 * m_true
    material = seed.copy()
    # The upper control knows both the truth neighbourhood and its nonzero support.
    support = m_true > 0
    initial, residual0 = None, None
    updates = 0
    error = None
    for _ in range(4):
        current, total, effective, state_error = op.forward(material, tangent=True)
        residual = op.receive(current) - op.Y
        loss = norm2(residual) / op.scale
        if initial is None:
            initial = loss
        if residual0 is None:
            residual0 = loss
        if state_error > 1e-8 or perf_counter() > deadline:
            error = "initial_or_restart_expired"
            break
        e = op.z * total[support]
        receive = effective[:, support]
        weight = (abs(receive)**2).T @ op.mask * abs(e)**2
        damping = .02 * max(float(weight.sum() / len(e)), 1e-20)

        def linear(d):
            residual_linear = residual + np.where(op.mask, receive @ (e * d[:, None]), 0)
            value = (norm2(residual_linear) + damping * norm2(d)) / op.scale
            v = receive.conj().T @ np.where(op.mask, residual_linear, 0)
            grad = 2 * (np.sum((v.conj() * e).real, axis=1) + damping * d) / op.scale
            return value, grad

        sol = minimize(linear, np.zeros(len(e)), jac=True, method="L-BFGS-B",
                       bounds=list(zip(-material[support], (op.upper - material)[support], strict=True)),
                       options=dict(maxiter=10, maxfun=28, gtol=1e-9))
        for step in (1., .5, .25):
            if perf_counter() >= deadline:
                break
            trial = material.copy()
            trial[support] += step * sol.x
            trial = np.clip(trial, 0, op.upper)
            new_current, _, _, state_error_trial = op.forward(trial)
            new_loss = norm2(op.receive(new_current) - op.Y) / op.scale
            if state_error_trial <= 1e-8 and new_loss < loss and perf_counter() <= deadline:
                material = trial
                updates += 1
                error = None
                residual0 = new_loss
                break
        else:
            error = "nondecreasing"
            break

    l2 = np.linalg.norm(material - m_true) / max(np.linalg.norm(m_true), 1e-30)
    feature = truth.get("feature_fraction")
    feature_ratio, feature_mean = None, None
    if feature is not None and np.sum(feature) > 0:
        feature_mean = float(np.dot(feature, material) / np.sum(feature))
        truth_mean = float(np.dot(feature, m_true) / np.sum(feature))
        feature_ratio = feature_mean / truth_mean if truth_mean > 0 else None
    # Also record the actual original-frequency truth discrepancy for the
    # interpretation of the finite inverse mesh.
    ref = op.forward(m_true)
    truth_res = np.sqrt(norm2(op.receive(ref[0]) - op.Y) / op.scale)
    qualified = updates >= 1 and l2 <= .25 and (l2 <= .09 or (l2 <= .12 and np.sqrt(residual0 / initial) <= .8))
    if feature_ratio is not None:
        qualified = qualified and feature_ratio >= .50
    if qualified and feature_mean is not None and feature_ratio is None:
        qualified = feature_mean <= .1
    row = dict(qualified=bool(qualified), starter_l2=.1, selected_l2=float(l2),
               initial_fit=float(np.sqrt(initial)), selected_fit=float(np.sqrt(residual0)),
               truth_fit=float(truth_res), noise_fit=op.delta/np.sqrt(op.scale),
               updates=updates, feature_retention=feature_ratio, feature_mean=feature_mean, stop=error,
               scope="truth-support restricted original-frequency restart")
    return row, material


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["basin", "weak", "fresnel", "multiring"])
    parser.add_argument("--file", default="upper.json")
    args = parser.parse_args()
    wall, cpu = perf_counter(), process_time()
    history_path = DIR3 / "results/audit/scores.csv"
    historical = list(csv.DictReader(history_path.open()))
    rows = []
    for case in load_manifest():
        if case["group"] not in args.groups:
            continue
        for band in case["bands"]:
            begun, cpu0 = perf_counter(), process_time()
            name = f"{case['id']}--{band}"
            if case["group"] == "fresnel":
                freq = int(band)
                entries = []
                for item in historical:
                    if item["observation_id"] not in case["originals"] or int(float(item["frequency_hz"])) != freq * 10**9:
                        continue
                    if item["arm"] not in ("dbim", "soft_cie", "hard_cie") or not item["held_double"]:
                        continue
                    entries.append({k: float(item[k]) for k in
                                    ("fit_relative", "held_source_only", "held_receiver_only", "held_double")}
                                   | {"arm": item["arm"]})
                best = min(entries, key=lambda x: max(x["held_source_only"], x["held_receiver_only"],
                                                     x["held_double"]), default=None)
                row = dict(qualified=bool(best and max(best[k] for k in ("held_source_only", "held_receiver_only",
                                                                        "held_double")) < .9),
                           scope="historical same-fold physical port prediction; per-frequency only",
                           selected=best, prior_arms=entries)
            else:
                arrays = load(DATA / "online" / (name + ".npz"))
                truth = load(DATA / "offline" / (name + ".npz"))
                limit = 55. if case["group"] == "multiring" else 16.
                with threadpool_limits(limits=1, user_api="blas"):
                    row, material = perturbed_restart(arrays, truth, begun + limit)
                (HERE / "upper_material").mkdir(exist_ok=True)
                np.save(HERE / "upper_material" / (name + ".npy"), material)
            rows.append(dict(case=case["id"], group=case["group"], band=band,
                             wall_s=perf_counter()-begun, cpu_s=process_time()-cpu0, **row))
            print(name, row["qualified"], row.get("selected_l2"), row.get("selected"),
                  round(perf_counter()-begun, 3), flush=True)
            (HERE / args.file).write_text(json.dumps(dict(rows=rows, wall_s=perf_counter()-wall,
                                                          cpu_s=process_time()-cpu), indent=2)+"\n")


def load_manifest():
    return json.loads((DATA / "manifest.json").read_text())["cases"]


if __name__ == "__main__":
    main()
