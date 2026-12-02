"""Offline original-frequency endpoint replay for Gate-1."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter, process_time
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning
from scipy.ndimage import binary_fill_holes
from scipy.sparse.linalg import LinearOperator, gmres
from threadpoolctl import threadpool_limits

from prepare import HERE, DATA, load
from exact import Ports, norm2


ARMS = ("dbim_tv", "soft_cie", "hard_cie", "cayley_cie", "cayley_rrr")
LABELS = ("DBIM+TV", "Soft CIE", "Hard CIE", "Cayley-CIE", "Cayley-RRR")
FOLDS = ("source_only", "receiver_only", "double", "joint_physical")
GROUPS = ("basin", "weak", "fresnel", "multiring")
ENDPOINTS = ("raw", "selected")
STATE_TOL = 1e-7
REPLAY_ERRORS = (KeyError, ValueError, ArithmeticError, TimeoutError, LinAlgWarning,
                 np.linalg.LinAlgError, MemoryError)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def rms(values, weights):
    mean = ratio(float(np.dot(weights, values**2)), float(weights.sum()))
    return float(np.sqrt(mean)) if mean is not None else None


def iou(a, b):
    return ratio(np.count_nonzero(a & b), np.count_nonzero(a | b))


def material_metrics(m, private, feature_nominal):
    if "material" not in private:
        return {"peak": float(m.max(initial=0))}
    truth = private["material"].ravel()
    difference = m - truth
    result = dict(relative_l2=ratio(np.linalg.norm(difference), np.linalg.norm(truth)),
                  material_rms=float(np.sqrt(np.mean(difference**2))),
                  peak=float(m.max(initial=0)))
    for label, key in (("inside", "interior"), ("background", "background"),
                       ("cavity", "cavity"), ("strong", "strong_fraction"),
                       ("feature", "feature_fraction")):
        if key not in private:
            continue
        region = private[key].astype(float).ravel()
        result[f"{label}_rms"] = rms(difference, region)
        result[f"{label}_mean"] = ratio(np.dot(region, m), region.sum())
        result[f"{label}_truth_mean"] = ratio(np.dot(region, truth), region.sum())
    threshold = .15 * np.max(truth)
    reference = (truth >= threshold).reshape(private["material"].shape)
    predicted = (m >= threshold).reshape(reference.shape)
    void_reference = (binary_fill_holes(reference) & ~reference)
    void_predicted = (binary_fill_holes(predicted) & ~predicted)
    result["support_iou"] = iou(reference, predicted)
    cavity = private["cavity"].astype(bool).ravel()
    if cavity.any():
        result["cavity_fill"] = float(np.mean(predicted.ravel()[cavity]))
        result["cavity_fill_excess_rms"] = rms(np.maximum(difference, 0.), cavity)
        result["cavity_iou"] = iou(void_reference, void_predicted)
    if "feature_mean" in result and result["feature_mean"] is not None:
        truth_mean = result["feature_truth_mean"]
        result["feature_retention"] = ratio(result["feature_mean"], truth_mean)
        result["feature_mean_error"] = abs(result["feature_mean"] - truth_mean)
        result["feature_nominal_positive"] = feature_nominal
        if truth_mean == 0. and feature_nominal is not None:
            result["negative_to_positive"] = ratio(result["feature_mean"], feature_nominal)
    return result


def mask_score(prediction, reference, mask):
    observed = reference[mask]
    if not observed.size:
        return 0., 0., 0
    if not np.isfinite(observed).all() or not np.isfinite(prediction[mask]).all():
        raise ValueError("Nonfinite value on a physical observation channel")
    return norm2(prediction[mask] - observed), norm2(observed), int(observed.size)


def add_port_scores(row, pairs):
    for key, (sse, signal, count) in pairs.items():
        relative_sse = ratio(sse, signal)
        row[key] = np.sqrt(relative_sse).item() if relative_sse is not None else None
        row[key + "_sse"] = float(sse)
        row[key + "_signal_sq"] = float(signal)
        row[key + "_n"] = int(count)
    return row


def train_column_index(arrays, private):
    # The native views use the first public fitted columns. Inherited views
    # may have irregular source masks. Verify exact source arrays after IDs.
    public_b, private_b = arrays["B"], private["B"]
    if "source_ids" in private and "source_ids" in arrays:
        ids = {int(i): j for j, i in enumerate(private["source_ids"])}
        indices = np.array([ids.get(int(i), -1) for i in arrays["source_ids"]])
        if (indices >= 0).all() and np.array_equal(public_b, private_b[:, indices]):
            return indices
    hashes = {np.ascontiguousarray(v).tobytes(): index for index, v in enumerate(private_b.T)}
    indices = np.array([hashes.get(np.ascontiguousarray(v).tobytes(), -1) for v in public_b.T])
    if (indices < 0).any():
        return None
    return indices


def original_current(op, m, incident, deadline):
    """Solve the same fixed Green equation at high accuracy for full views."""
    if np.count_nonzero(m) <= 4096:
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            current, _, _, backward = op.forward(m, incident=incident)
        return current, backward, "direct"
    chi = op.z * m
    dimension = len(m)
    lhs = LinearOperator((dimension, dimension), dtype=np.complex128,
                         matvec=lambda q: q - chi * op.volume.apply(q[:, None])[:, 0])
    current = np.empty(incident.shape, dtype=complex)
    backward = 0.
    for source, rhs in enumerate((chi[:, None] * incident).T):
        def check_deadline(_):
            if perf_counter() > deadline:
                raise TimeoutError("independent full-grid replay reached its time cap")
        check_deadline(None)
        if not norm2(rhs):
            current[:, source] = 0.
            continue
        value, info = gmres(lhs, rhs, rtol=5e-10, atol=0., restart=50, maxiter=16,
                            callback=check_deadline, callback_type="pr_norm")
        residual = np.linalg.norm(lhs @ value - rhs) / np.linalg.norm(rhs)
        backward = max(backward, float(residual))
        if info or residual > STATE_TOL:
            raise ArithmeticError(f"original Green solve did not converge for source {source}: {residual:g}")
        current[:, source] = value
    return current, backward, "fft_gmres"


class Band:
    def __init__(self, name, case):
        self.name = name
        filename = f"{case['id']}--{name}.npz"
        self.online = load(DATA / "online" / filename)
        self.private = load(DATA / "offline" / filename)
        self.op = Ports(self.online)
        self.train_columns = train_column_index(self.online, self.private)
        self.measurements = self.private["Y"]
        self.masks = {key: self.private[key].astype(bool) for key in FOLDS[:3]}
        self.joint_provenance = "frozen_joint_physical"
        if "joint_physical" in self.private:
            self.masks["joint_physical"] = self.private["joint_physical"].astype(bool)
        else:
            self.joint_provenance = "pooled_three_disjoint_holdout_folds"
            self.masks["joint_physical"] = np.logical_or.reduce(tuple(self.masks.values()))
        if max(np.count_nonzero(self.masks[a] & self.masks[b])
               for a, b in ((FOLDS[0], FOLDS[1]), (FOLDS[0], FOLDS[2]), (FOLDS[1], FOLDS[2]))) > 0:
            raise ValueError(f"Overlapping primary holdout masks in {filename}")
        self.vertex_phi = None

    def replay(self, material, deadline):
        op = self.op
        if material.size != len(op.B) or not np.all(np.isfinite(material)):
            raise ValueError("Endpoint material size or finiteness is invalid")
        if np.any(material < -1e-9) or np.any(material > op.upper + 1e-9):
            raise ValueError("Endpoint outside the frozen contrast/ROI box")
        start = perf_counter()
        cpu = process_time()
        currents, backward, solver = original_current(op, material, self.private["B"], deadline)
        if self.train_columns is not None:
            current_train = currents[:, self.train_columns]
        else:
            current_train, check_backward, _ = original_current(op, material, op.B, deadline)
            backward = max(backward, check_backward)
        if backward > STATE_TOL:
            raise ArithmeticError(f"original Green backward residual {backward:g} exceeded verification gate")
        prediction = self.private["S"] @ currents
        pairs = {name: mask_score(prediction, self.measurements, mask)
                 for name, mask in self.masks.items()}
        pairs["train"] = mask_score(op.receive(current_train), op.Y, op.mask)
        if "certificate_vertex" in self.private and self.vertex_phi is None:
            vertex, _, _, _ = op.forward(self.private["certificate_vertex"].ravel())
            sse, scale, _ = mask_score(op.receive(vertex), op.Y, op.mask)
            self.vertex_phi = ratio(.5 * sse, scale)
        sse, norm, _ = pairs["train"]
        phi = ratio(.5 * sse, norm)
        result = dict(
            original_backward=backward, replay_solver=solver,
            train_radius=op.delta, train_residual=np.sqrt(sse).item(),
            train_radius_relative=ratio(op.delta, np.sqrt(norm)),
            train_over_radius=ratio(np.sqrt(sse), op.delta),
            train_in_noise=np.sqrt(sse).item() <= op.delta * (1. + 1e-9),
            phi=phi, vertex_phi=self.vertex_phi,
            below_vertex=(phi < self.vertex_phi - 1e-10
                          if self.vertex_phi is not None else None),
            joint_provenance=self.joint_provenance,
            replay_wall_s=perf_counter() - start, replay_cpu_s=process_time() - cpu)
        return result, pairs


def certificate(arrays, record, selected, m, joint, byband, cap):
    fields = ("paid_m", "paid_wall", "paid_fit", "paid_step")
    if not all(key in arrays for key in fields):
        return {"audit_check": "missing_paid_arrays"}
    paid_m = arrays["paid_m"]
    wall, objective, steps = (arrays[key].ravel() for key in fields[1:])
    if len(paid_m) != len(wall) or len(wall) != len(objective) or len(wall) != len(steps):
        return {"audit_check": "misaligned_paid_arrays"}
    eligible = (wall <= cap) & np.isfinite(wall) & np.isfinite(objective)
    same = np.array([np.array_equal(a.ravel(), m) for a in paid_m], dtype=bool)
    matches = np.flatnonzero(same & eligible)
    row = dict(paid_count=len(wall), paid_on_time=int(eligible.sum()),
               paid_matching=int(len(matches)), cap_wall_s=cap)
    if not len(matches):
        return row | {"audit_check": "selected_not_paid" if selected else "raw_not_paid"}
    index = matches[np.argmin(objective[matches])]
    if selected and objective[index] > min(objective[eligible]) + 1e-12:
        return row | {"audit_check": "selected_not_best_paid"}
    reference = float(objective[index])
    pooled = ratio(joint["train"][0], joint["train"][1])
    per_band = [ratio(v["train"][0], v["train"][1]) for v in byband]
    conventions = {
        "pooled_normalized_sse": pooled,
        "mean_band_normalized_sse": float(np.mean(per_band)),
        "sum_band_normalized_sse": float(np.sum(per_band)),
    }
    convention = record.get("paid_fit_metric", "mean_band_normalized_sse")
    if convention not in conventions:
        return row | {"audit_check": "unknown_paid_fit_metric"}
    discrepancy = abs(conventions[convention] - reference)
    tolerance = 2e-7 * max(1., abs(reference))
    return row | dict(
        audit_check="verified" if discrepancy <= tolerance else "independent_replay_disagrees",
        audit_convention=convention, audit_convention_from_receipt="paid_fit_metric" in record,
        paid_wall_s=float(wall[index]), paid_step=int(steps[index]),
        paid_reported_fit=reference, paid_replayed_fit=float(conventions[convention]),
        paid_abs_difference=float(discrepancy), paid_replay_tolerance=tolerance)


def make_fig(case, band, materials, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 6, figsize=(13.6, 5.1), layout="constrained")
    physical_shape = tuple(band.online["shape"])
    ref = band.private.get("material")
    limit = float(band.online["upper"])
    geometry = band.online["centers"].reshape(*physical_shape, 2)
    x, y = geometry[..., 0], geometry[..., 1]
    image = None
    for row, endpoint in enumerate(ENDPOINTS):
        for col, (arm, name) in enumerate(zip(("truth", *ARMS), ("Truth", *LABELS))):
            ax = axes[row, col]
            m = ref if arm == "truth" else materials.get((arm, endpoint))
            if m is None:
                ax.text(.5, .5, "Measured specimen" if arm == "truth" else "Pending",
                        ha="center", va="center", fontsize=9, transform=ax.transAxes)
            else:
                image = ax.pcolormesh(x, y, m.reshape(physical_shape), shading="nearest",
                                      cmap="viridis", vmin=0., vmax=limit, rasterized=True)
            if row == 0:
                ax.set_title(name, fontsize=10.)
            if col == 0:
                ax.set_ylabel(endpoint.capitalize())
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    if image is not None:
        fig.colorbar(image, ax=axes, label="Real contrast  χ", shrink=.84)
    fig.suptitle(case["id"], fontsize=10)
    fig.savefig(output / (case["id"] + ".png"), dpi=150)
    plt.close(fig)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".tmp").open("w") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def qualification(upper, case):
    flags = [upper.get((case["id"], band)) for band in case["bands"]]
    return "qualified" if all(flag is True for flag in flags) else (
        "not_qualified" if any(flag is False for flag in flags) else "upper_pending")


def nominal_feature(case):
    if "_null__" not in case["id"]:
        return None
    positive = case["id"].replace("_null__", "__")
    private = load(DATA / "offline" / f"{positive}--{case['bands'][0]}.npz")
    w = private["feature_fraction"].ravel()
    return ratio(np.dot(w, private["material"].ravel()), w.sum())


def score_case(case, runs, upper, output, replay_seconds, plot):
    records, coverage, materials = [], [], {}
    bands = None
    state = qualification(upper, case)
    run = runs / case["id"]
    nominal = nominal_feature(case) if run.is_dir() else None
    for arm in ARMS:
        prefix = run / arm
        paths = (prefix.with_suffix(".npz"), prefix.with_suffix(".json"))
        row = dict(case=case["id"], group=case["group"], cluster=case["cluster"],
                   arm=arm, qualification=state)
        found = sum(path.is_file() for path in paths)
        if found < 2:
            absent = {"qualified": "pending", "not_qualified": "not_eligible",
                      "upper_pending": "awaiting_upper"}[state]
            coverage.append(row | {"status": "incomplete_artifact" if found else absent})
            continue
        try:
            arrays = load(paths[0])
            receipt = json.loads(paths[1].read_text())
        except (OSError, ValueError, EOFError) as error:
            coverage.append(row | {"status": "incomplete_artifact", "error": str(error)})
            continue
        stop = receipt.get("status", receipt.get("stop"))
        row |= {"online_status": stop, "online_wall_s": receipt.get("elapsed_wall_s"),
                "online_cpu_s": receipt.get("elapsed_cpu_s"), "online_stop": receipt.get("stop"),
                "online_budget_s": receipt.get("budget_s")}
        if bands is None:
            bands = [Band(name, case) for name in case["bands"]]
        cache = {}
        for endpoint in ENDPOINTS:
            try:
                source = arrays[endpoint + "_m"]
                if np.iscomplexobj(source) and np.any(source.imag):
                    raise ValueError("Physical material coordinate has a nonzero imaginary component")
                material = source.real.ravel()
                deadline = perf_counter() + replay_seconds
                material_scores = material_metrics(material, bands[0].private, nominal)
                if material.size == len(bands[0].op.B) and np.isfinite(material).all():
                    materials[arm, endpoint] = material
                identifier = material.tobytes()
                if identifier not in cache:
                    cache[identifier] = []
                    for band in bands:
                        try:
                            cache[identifier].append(band.replay(material, deadline))
                        except REPLAY_ERRORS as error:
                            cache[identifier].append(str(error))
                results = cache[identifier]
                pending = [band.name for band, result in zip(bands, results, strict=True)
                           if isinstance(result, str)]
                if pending:
                    detail = row | material_scores | dict(endpoint=endpoint, audit_check="unresolved_band")
                    for band, result in zip(bands, results, strict=True):
                        view = detail | {"band": band.name}
                        if isinstance(result, str):
                            records.append(view | {"replay": "unresolved", "error": result})
                        else:
                            information, pair = result
                            records.append(add_port_scores(view | information | {"replay": "resolved"}, pair))
                    raise ArithmeticError("Unresolved bands: " + ", ".join(pending))
                pairs = [pair for _, pair in results]
                all_keys = (*FOLDS, "train")
                pooled = {key: tuple(sum(item[key][i] for item in pairs) for i in range(3))
                          for key in all_keys}
                audit = certificate(arrays, receipt, endpoint == "selected", material, pooled,
                                    pairs, case["wall_cap_s"])
                fold_row = row | material_scores | audit | {"endpoint": endpoint, "replay": "resolved"}
                records.append(add_port_scores(fold_row | {
                    "band": "pooled", "replay_solver": "pooled_original_frequency",
                    "replay_wall_s": sum(x["replay_wall_s"] for x, _ in results),
                    "replay_cpu_s": sum(x["replay_cpu_s"] for x, _ in results),
                    "train_in_noise": all(x["train_in_noise"] for x, _ in results),
                    "original_backward": max(x["original_backward"] for x, _ in results),
                    "phi": ratio(.5*pooled["train"][0], pooled["train"][1]),
                }, pooled))
                for band, (information, pair) in zip(bands, results, strict=True):
                    records.append(add_port_scores(fold_row | {"band": band.name} | information, pair))
                coverage.append(row | {"endpoint": endpoint, "status": "resolved"} | audit)
            except REPLAY_ERRORS as exc:
                unresolved = row | {"endpoint": endpoint, "status": "unresolved", "error": str(exc)}
                coverage.append(unresolved)
                records.append(unresolved | {"band": "pooled", "replay": "unresolved"})
    if plot and materials:
        make_fig(case, bands[0], materials, output)
    return records, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "scoring")
    parser.add_argument("--upper", nargs="+", type=Path,
                        default=(HERE / "upper.json", HERE / "upper_multiring.json"))
    parser.add_argument("--replay-seconds", type=float, default=90.)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    started, cpu_started = perf_counter(), process_time()
    args.out.mkdir(exist_ok=True, parents=True)
    figs = args.out / "figures"
    if not args.no_figures:
        figs.mkdir(exist_ok=True)
    manifest = json.loads((DATA / "manifest.json").read_text())["cases"]
    upper = {(q["case"], q["band"]): q["qualified"]
             for path in args.upper if path.is_file()
             for q in json.loads(path.read_text())["rows"]}
    rows, coverage = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for case in manifest:
            if case["group"] in args.groups:
                scored, status = score_case(case, args.run_dir, upper, figs,
                                            args.replay_seconds, not args.no_figures)
                rows.extend(scored)
                coverage.extend(status)
                print(case["id"], dict(Counter(r["status"] for r in status)), flush=True)
    write_csv(args.out / "metrics.csv", rows)
    write_csv(args.out / "coverage.csv", coverage)
    selected_fields = ("case", "group", "cluster", "band", "arm", "qualification", "replay",
                       "audit_check", "online_stop", "train", "source_only", "receiver_only",
                       "double", "joint_physical", "relative_l2", "inside_rms", "background_rms",
                       "cavity_fill", "cavity_iou", "feature_retention", "feature_mean",
                       "negative_to_positive", "strong_rms", "below_vertex")
    selected = [{key: r[key] for key in selected_fields if key in r}
                for r in rows if r.get("endpoint") == "selected"]
    by_group = {group: dict(Counter(r["status"] for r in coverage if r["group"] == group))
                for group in args.groups}
    summary = dict(groups=args.groups, run_dir=str(args.run_dir), metrics_rows=len(rows),
                   coverage=dict(Counter(r["status"] for r in coverage)),
                   coverage_by_group=by_group, selected=selected,
                   qualification=dict(Counter(r["qualification"] for r in coverage)),
                   paid_audit=dict(Counter(r["audit_check"] for r in coverage if "audit_check" in r)),
                   wall_s=perf_counter() - started, cpu_s=process_time() - cpu_started)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
