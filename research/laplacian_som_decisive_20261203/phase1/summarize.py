"""Aggregate paired evidence by material and render the decision figures."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"
COLORS = dict(native="#233849", feedback8="#bd541d", cgls8="#16756f", full_ls="#79628c")
LABEL = dict(native="Native CIE–FFT-TSOM", feedback8="Block feedback", cgls8="Full-dark CGLS", full_ls="Exact full LS")


def rows(filename):
    with (OUT / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def group(values, key):
    separated = defaultdict(list)
    for row in values:
        separated[row[key]].append(row)
    return separated


def metrics(values, key):
    return np.array([float(row[key]) for row in values])


def direction_summary(mechanism, diagnostics):
    calls = [r for r in mechanism if r["basis"] == "native" and r["snapshot"] != "step1"]
    valid = [r for r in diagnostics if r["basis"] == "native" and r["snapshot"] != "step1"
             and r["system"] == "full_ls"]
    per_arm = {}
    per_material = {}
    for equation, arms in group(calls, "system").items():
        per_arm[equation] = {
            arm: {key: float(np.nanmedian(metrics(rr, key))) for key in
                  ("coarse_error_rel", "coarse_error_over_dark", "material_step_error_rel",
                   "material_update_truth_l2", "gradient_angle_deg", "joint_objective")}
            for arm, rr in group(arms, "arm").items()}
        selected = [row for row in arms if row["arm"] == "A1"]
        per_material[equation] = {
            obj: {key: float(np.nanmedian(metrics(rr, key))) for key in
                  ("coarse_error_rel", "coarse_error_over_dark", "material_step_error_rel",
                   "material_step_error_abs", "coarse_oracle_norm")}
            for obj, rr in group(selected, "object").items()}
    return dict(
        diagnostics_rows=len(diagnostics), method_rows=len(mechanism),
        history_rows=len(valid), median_by_system_and_arm=per_arm,
        material_median_A1=per_material,
        gate_count=sum(k["coarse_error_rel"] > .10 for k in per_material["full_ls"].values()),
        history_min_coarse_rcond=float(min(metrics(valid, "rcond_coarse"))),
        history_min_fine_rcond=float(min(metrics(valid, "rcond_fine"))),
        history_dark_vs_full_median=float(np.median(metrics(valid, "dark_vs_full_oracle_rel"))),
        full_ls_equivalence_max=float(max(metrics([r for r in diagnostics if r["system"] == "full_ls"], "exact_equivalence_rel"))),
        dark_equivalence_max=float(max(metrics([r for r in diagnostics if r["system"] == "dark"], "exact_equivalence_rel"))),
        reduced_gradient_fd_rel_max=max(float(row["reduced_gradient_fd_rel"]) for row in valid if row["reduced_gradient_fd_rel"]),
        reduced_gradient_fd_abs_max=max(float(row["reduced_gradient_fd_abs"]) for row in valid if row["reduced_gradient_fd_abs"]),
    )


def pair_delta(left, right, metric):
    lm, rm = {r["observation"]: r for r in left}, {r["observation"]: r for r in right}
    paired = defaultdict(list)
    for key in sorted(lm.keys() & rm.keys()):
        a, b = lm[key], rm[key]
        paired[a["object"]].append(float(a[metric]) - float(b[metric]))
    delta = np.array([np.mean(paired[key]) for key in sorted(paired)])
    rng = np.random.default_rng(20261203)
    resample = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    return {"mean_delta": float(delta.mean()), "CI95": np.quantile(resample, [.025, .975]).tolist(),
            "wins": int(np.count_nonzero(delta < 0)), "objects": len(delta),
            "object_mean_delta": dict(zip(sorted(paired), map(float, delta), strict=True)),
            "observations": len(lm.keys() & rm.keys())}


def end_summary(values):
    by_policy = {}
    score_fields = ("material_l2", "target_l2", "background_rmse", "peak_absolute_error", "iou",
                    "held_out_rel", "physical_fit", "untransformed_state", "cie_state", "paid_wall", "paid_cpu")
    for policy, entries in group(values, "policy").items():
        if policy == "trace":
            continue
        datasets = group(entries, "arm")
        aggregated = {arm: dict({key: float(np.mean([
            np.mean(metrics(member, key)) for member in group(item, "object").values()])) for key in score_fields},
            observations=len(item), object_count=len(group(item, "object")),
            selected_iteration_median=float(np.median(metrics(item, "iteration"))),
            successes=sum(row["success"] == "True" for row in item))
            for arm, item in datasets.items()}
        comparisons = {
            f"feedback_vs_{control}": {key: pair_delta(datasets["feedback8"], datasets[control], key)
                for key in ("material_l2", "target_l2", "held_out_rel", "physical_fit", "untransformed_state")}
            for control in ("cgls8", "native")}
        by_policy[policy] = dict(arms=aggregated, pairs=comparisons)
    return by_policy


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def mechanism_fig(values, summary):
    plt.rcParams.update({"figure.dpi": 125, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titleweight": "semibold"})
    selected = summary["material_median_A1"]
    objects = sorted(selected["full_ls"])
    labels = [x.replace("_", " ").title() if x != "austria" else "Austria" for x in objects]
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.0), layout="constrained")
    x = np.arange(len(objects))
    for name, label, offset, color in (("dark", "Weak-state equation", -.19, "#8699a3"),
                                       ("full_ls", "Full state + receiver LS", .19, "#bd541d")):
        meas = [100 * selected[name][o]["coarse_error_rel"] for o in objects]
        ax[0].bar(x + offset, meas, .36, color=color, label=label)
    ax[0].axhline(10, color="#455663", linestyle="--", linewidth=1, label="Decision threshold")
    ax[0].set_xticks(x, labels, rotation=27, ha="right")
    ax[0].set_ylabel("Retained-current error (%)")
    ax[0].set_title("Archived CIE steps 10, 50, and 200")
    ax[0].legend(frameon=False, fontsize=8)
    scan = [r for r in values if r["dataset"] == "grid_pair" and r["noise_nominal"] == "0.02"
            and r["arm"] == "A1" and r["system"] == "full_ls"]
    for case, members in group(scan, "object").items():
        for basis, subset in group(members, "basis").items():
            color = "#bd541d" if case == "austria" else "#16756f"
            style = "solid" if basis == "fourier" else "dashed"
            for grid, line in sorted(group(subset, "grid").items()):
                line = sorted(line, key=lambda r: int(r["coarse_rank"]))
                ranks = metrics(line, "coarse_rank") / metrics(line, "dark_rank")
                ax[1].plot(100*ranks, 100*metrics(line, "coarse_error_rel"), color=color, linestyle=style,
                           alpha=1 if grid == "32" else .50, marker="o" if grid == "32" else "x",
                           label=f"{case.replace('_', ' ').title()} · {basis} · {grid}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Retained fraction of dark space (%)")
    ax[1].set_ylabel("Retained-current error (%)")
    ax[1].set_title("Paired 24² and 32² oracles · 2% nominal noise")
    ax[1].legend(frameon=False, ncol=2, fontsize=7)
    save(fig, "schur_mechanism")


def online_fig(values, summary60, summary200):
    fig, ax = plt.subplots(1, 3, figsize=(13.7, 4.2), layout="constrained")
    trace = [r for r in values if r["policy"] == "trace"]
    for arm, entries in group(trace, "arm").items():
        per_step = sorted(group(entries, "iteration").items(), key=lambda item: int(item[0]))
        a = [int(i) for i, _ in per_step]
        for j, key in enumerate(("material_l2", "held_out_rel")):
            ax[j].plot(a, [np.mean(metrics(rr, key)) for _, rr in per_step],
                       color=COLORS[arm], label=LABEL[arm], linewidth=2)
    for a, key in zip(ax[:2], ("Material relative L2", "Held-out complex-field error")):
        a.axvline(50, color=".8", linewidth=.8)
        a.axvline(125, color=".8", linewidth=.8)
        a.set_xlabel("Outer updates")
        a.set_ylabel(key)
        a.set_xticks([0, 50, 125, 200])
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Material error")
    ax[1].set_title("Original-physics port predictions")
    points = ((summary60, "fixed60", "60 updates"), (summary60, "common_wall", "60 common wall"),
              (summary200, "fixed200", "200 updates"), (summary200, "common_wall", "200 common wall"))
    for i, (summary, key, label) in enumerate(points):
        pairs = summary[key]["pairs"]["feedback_vs_cgls8"]
        for k, (measure, color) in enumerate((("material_l2", "#bd541d"), ("held_out_rel", "#16756f"))):
            center = pairs[measure]["mean_delta"]
            low, high = pairs[measure]["CI95"]
            ax[2].errorbar(center, i + (.13 if k else -.13), xerr=[[center-low], [high-center]], fmt="o",
                           capsize=2, color=color, label=measure.replace("_", " ") if i == 0 else None)
    ax[2].set_yticks(range(len(points)), [item[2] for item in points])
    ax[2].invert_yaxis()
    ax[2].axvline(0., color="#455663", linewidth=1, linestyle="--")
    ax[2].set_xlabel("Feedback minus CGLS8 (95% paired interval)")
    ax[2].set_title("Six material clusters")
    ax[2].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "online_paired")


def maps():
    from mechanism import truth_and_ports
    views = ("austria__half", "closed_shell__full", "weak_dual__full", "open_cavity__half")
    methods = ("native", "cgls8", "feedback8", "full_ls")
    fig, ax = plt.subplots(len(views), len(methods) + 1, figsize=(11, 8.45), layout="constrained")
    for i, view in enumerate(views):
        truth, _, _ = truth_and_ports(view.split("__")[0], 32)
        a = ax[i, 0]
        image = a.imshow(truth.reshape(32,32), vmin=0, vmax=6, cmap="magma", origin="lower")
        a.set_ylabel(view.replace("__", " · ").replace("_", " "))
        for j, method in enumerate(methods, 1):
            with np.load(OUT / "online_200" / f"{view}--{method}.npz") as archive:
                ax[i, j].imshow(archive["chi"][-1].reshape(32,32), vmin=0, vmax=6, cmap="magma", origin="lower")
        for a in ax[i]:
            a.set_xticks([])
            a.set_yticks([])
    for j, title in enumerate(("Reference", *(LABEL[method] for method in methods))):
        ax[0, j].set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, label="Contrast χ", fraction=.02, pad=.02)
    save(fig, "material_same_scale")


def main():
    FIG.mkdir(exist_ok=True)
    a, d = rows("MECHANISM.csv"), rows("SCHUR_DIAGNOSTICS.csv")
    s, t = rows("ONLINE_SCORED.csv"), rows("ONLINE_200_SCORED.csv")
    m, o, ext = direction_summary(a,d), end_summary(s), end_summary(t)
    (OUT / "SUMMARY.json").write_text(json.dumps({"mechanism":m, "online60":o, "online200":ext},
                                                indent=2, allow_nan=False) + "\n")
    mechanism_fig(a,m)
    online_fig(t,o,ext)
    maps()


if __name__ == "__main__":
    main()
