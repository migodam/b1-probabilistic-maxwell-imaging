"""Join physics-scored per-object rows and write same-quality cost curves."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import csv
import json
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / ".artifacts" / HERE.name
TOLERANCE = .05
COLORS = ("#00747b", "#a64e23", "#2d55a0", "#593c81", "#437032")


def load(path):
    return json.loads(path.read_text())


def joint_gate(trace, goal):
    if goal is None:
        return None
    # Only compare a single online candidate at each paid checkpoint.
    keys = ("material", "held_common")
    if goal["domain"] == "TM compact" and goal.get("held_space_native") is not None:
        keys += ("held_space_native",)
    return next((item for item in trace if all(
        item.get(key) is not None and item[key] <= (1 + TOLERANCE) * goal[key] + 1e-10
        for key in keys
    )), None)


def tm_rows():
    out = []
    for r in load(RUN / "tm/tm_results.json"):
        cfg = dict(domain="TM " + r["family"], object=r.get("object_id"),
                   case=r["scenario_id"], observation=r["observation_id"],
                   front=r["model"], solver=r["backend"], implementation=r["engine"],
                   grid=32, masked=bool(r["software_mask"]), stop=r["stop_reason"])
        if r.get("status") != "scored":
            out.append(cfg | dict(status=r["status"], wall_s=r["wall_seconds"], trace=[]))
            continue
        def unpack(row, c, seconds):
            return dict(material=row.get("fine_material_l2_relative"),
                        material_coarse=row.get("material_l2_relative"),
                        target_interior=row.get("fine_target_interior_l2_relative"),
                        background_over_total=row.get("fine_background_ghost_l2_over_total_truth"),
                        held_common=row.get("held_common"), held_native=row.get("held_native"),
                        held_noisy=row.get("held_noisy"),
                        held_space_native=row.get("held_350_software_native"),
                        held_space_common=row.get("held_350_software_common"),
                        held_space_noisy=row.get("held_350_software_noisy"),
                        wall_s=seconds, g_mvp=c["green_forward_rhs"]+c["green_adjoint_rhs"],
                        lu=c["state_factorizations"], rhs_fwd=c["forward_rhs"], rhs_adj=c["adjoint_rhs"])
        trace = [unpack(t, t, t["wall_seconds"]) for t in r["trace"]]
        out.append(cfg | unpack(r, r["costs"], r["wall_seconds"])
                   | dict(cpu_s=r["cpu_seconds"], trace=trace, status="scored",
                          shared_setup_s=None, source=r["run"]))
    return out


@lru_cache(maxsize=4)
def te_material_quadratic(name, grid):
    from te2d import run as physics

    sub = 16
    axis = ((np.arange(grid*sub) + .5) / (grid*sub) - .5) * physics.SIDE
    samples, _ = physics.material_samples(name, axis[None, :], axis[:, None])
    truth = samples @ physics.TRUTH[name]
    summed = truth.reshape(grid, sub, grid, sub).sum(axis=(1, 3)).ravel()
    return summed, float(np.vdot(truth, truth).real), sub


def te_rows():
    rows = []
    for sub in ("", "refine_n24"):
        folder = RUN / "te2d" / sub
        saved = load(folder / "results.json")
        grid = saved["metadata"]["inverse_grid"]
        with np.load(folder / "observations_and_reconstructions.npz") as linear:
            for r in saved["scores"]:
                group = (r["object"], r["scenario"], r["arm"])
                basis = linear[f"{r['object']}_material_basis"]
                cell_sum, truth_norm_squared, sub = te_material_quadratic(r["object"], grid)
                gram = sub**2 * (basis.T @ basis)
                pull = basis.T @ cell_sum

                def material(coefficients):
                    q = np.asarray(coefficients)
                    squared = q @ gram @ q - 2*q @ pull + truth_norm_squared
                    return float(np.sqrt(max(0., squared / truth_norm_squared)))

                trace = [
                    dict(material=material(t["coefficients"]),
                         held_common=t["physical_held_rel"], wall_s=t["wall_s"], g_mvp=t.get("G_rhs", t.get("G_effective_rhs")),
                         lu=t["material_lu"], rhs_fwd=t["material_rhs"], rhs_adj=0)
                    for t in saved["paths"]["/".join(group)]
                ]
                if abs(trace[-1]["material"] - r["material_rel_l2"]) > 1e-11:
                    raise ArithmeticError("The continuous TE material metric disagrees with the endpoint.")
                rows.append(dict(domain="TE", object=r["object"], case=r["scenario"],
                    observation=r["observation_id"], front=r["arm"], solver="gn_lm", implementation=r["arm"], grid=grid,
                    material=r["material_rel_l2"], material_basis_continuous=r["basis_continuous_rel_l2"],
                    target_interior=r["inside_rel_l2"], background_rms=r["background_rms"],
                    held_native=r["held_rel_native"], held_common=r["held_rel_physical"],
                    held_noisy=r["held_rel_physical_noisy"], held_space_native=r["held_rel_native"],
                    wall_s=r["wall_s"], cpu_s=r["cpu_s"], g_mvp=r.get("G_rhs", r.get("G_effective_rhs")),
                    lu=r["material_lu"], rhs_fwd=r["material_rhs"], rhs_adj=0,
                    port_lu=r["port_lu"], port_rhs=r["port_rhs"], stop=r["stop"], masked=r["scenario"]=="dropout",
                    status="scored", trace=trace))
    return rows


def three_rows():
    root = RUN / "vector3d"
    data = load(root / "results_vector3d.json")
    gates = load(root / "mesh_intervention_and_backend_gates.json")["gate_cases"]
    rows = []
    for record in data["records"]:
        c = record["contract"]
        pair = gates[c["observation_id"]]
        for name, r in record["arms"].items():
            front, backend = name.split("__")
            cost = r["cost"]
            trace = [
                dict(material=t["material_relative_l2"], held_common=t["audit_held"]["relative_l2"],
                     wall_s=t["online_wall_s"], g_mvp=t["online_cost"]["G_dense_mvp_rhs"],
                     lu=t["online_cost"]["material_lu_count"], rhs_fwd=t["online_cost"]["dense_solve_rhs"], rhs_adj=0)
                for t in r["audit_path"]
            ]
            if front == "full":
                trace = [
                    dict(material=t["material_relative_l2"], held_common=t["exact_held_relative_l2"],
                         wall_s=t["wall_s"], g_mvp=t["cost"]["G_dense_mvp_rhs"],
                         lu=t["cost"]["material_lu_count"], rhs_fwd=t["cost"]["dense_solve_rhs"], rhs_adj=0)
                    for t in pair["backends"][backend]["scored_incumbents"]
                ]
            shared = data["setups"][c["layout"]]
            rows.append(dict(domain="3D", object=c["specimen_family"], case=c["layout"],
                observation=c["observation_id"], grid=data["solver_ppw"], front=front, solver=backend,
                implementation=front, material=r["material_relative_l2"], held_native=r["native_waves"]["held"]["relative_l2"],
                held_common=r["exact_loaded_waves"]["held"]["relative_l2"],
                held_both=r["exact_loaded_waves"]["held_both"]["relative_l2"],
                wall_s=r["wall_s"], cpu_s=r["cpu_s"], g_mvp=cost["G_dense_mvp_rhs"],
                lu=cost["material_lu_count"], rhs_fwd=cost["dense_solve_rhs"], rhs_adj=0,
                shared_setup_s=next((shared[k] for k in ("total_s", "build_wall_s", "wall_s", "elapsed_s") if k in shared), None),
                stop=r["stop"], status="scored", trace=trace))
    return rows


def group_keys(row):
    separate = ""
    if row["domain"].startswith("TM "):
        if row["front"] in ("nominal_same_physics", "active_same_physics"):
            separate = "onsite_calibration"
        elif row["solver"] in ("gn_dpcs", "cie"):
            separate = "matched_dpcs"
    return row["domain"], row["observation"], row["grid"], row.get("masked", False), separate


def reference(row):
    domain = row["domain"]
    block = group_keys(row)[-1]
    if block == "onsite_calibration":
        return row["front"] == "active_same_physics"
    if block == "matched_dpcs":
        return row["solver"] == "gn_dpcs"
    if domain == "TM compact":
        return row["front"] == "full_port" and row["solver"] == "gn" and row["implementation"] == "direct"
    if domain.startswith("TM "):
        return row["front"] == "fixed" and row["solver"] == "gn"
    if domain == "TE":
        return row["front"] == "fixed"
    return row["front"] == "full" and row["solver"] == "analytic_trf"


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row if k != "trace"))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k:v for k,v in r.items() if k != "trace"} for r in rows)


def make_graph(out, rows):
    selected = [
        ("TM compact", "near_double__pec", 32, False,
         [("point", "gn", "direct"), ("full_port","gn_dpcs","direct"), ("full_port","cie","direct"),
          ("full_port","gn","reciprocal")],
         ["Point, GN", "Full, GN (DPCS start)", "Full, CIE", "Full, reciprocal GN"]),
        ("TE","high",24,True,
         [("finite_no_feedback","gn_lm","finite_no_feedback"), ("fixed","gn_lm","fixed"), ("schur","gn_lm","schur")],
         ["Finite, no feedback", "Exact, direct", "Exact, Schur"]),
        ("3D","close_tuned",24,False,
         [("no_feedback","analytic_trf","no_feedback"), ("full","analytic_trf","full"), ("full","powell","full")],
         ["No feedback, TRF", "Full, TRF", "Full, Powell"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7), layout="constrained")
    for i, (domain, case, grid, ellipse_only, methods, labels) in enumerate(selected):
        for key, label, color in zip(methods, labels, COLORS):
            r = next(r for r in rows if r["domain"] == domain and r["case"] == case and r["grid"] == grid
                     and tuple(r[x] for x in ("front", "solver", "implementation")) == key
                     and (not ellipse_only or r["object"] == "ellipse")
                     and (domain != "TM compact" or not r.get("masked", False)))
            path = r["trace"]
            axes[0,i].loglog([max(p["wall_s"], 1e-6) for p in path],
                             [100*p["held_common"] for p in path], ".-", color=color, label=label)
            axes[1,i].loglog([max(p["g_mvp"], 1) for p in path],
                             [100*p["material"] for p in path], ".-", color=color)
        axes[0,i].legend(fontsize=8, frameon=False)
        for j in (0, 1):
            axes[j,i].grid(alpha=.23)
        axes[0,i].set_title(("TM compact PEC double", "TE high-load ellipse, 24²", "3D close-tuned cavity")[i])
        axes[0,i].set_xlabel("Measured wall time (s)")
        axes[1,i].set_xlabel("Applied Green RHS-equivalent MVP")
    axes[0,0].set_ylabel("Common physical held error (%)")
    axes[1,0].set_ylabel("Material relative L2 (%)")
    fig.savefig(out / "quality_cost.png", dpi=170)
    plt.close(fig)


def tm_material_maps(out):
    methods = ("point", "without_feedback", "full_port")
    path = RUN / "tm/scored"
    fig, axes = plt.subplots(4, 5, figsize=(12, 9), layout="constrained")
    for case in range(4):
        files = [path / f"compact__{case:02d}__{m}__gn__0__direct.npz" for m in methods]
        files.append(path / f"compact__{case:02d}__full_port__cie__0__direct.npz")
        maps = []
        for file in files:
            with np.load(file) as arrays:
                truth = arrays["truth"]
                maps.append(arrays["material"])
        for col, field in enumerate((truth, *maps)):
            ax = axes[case, col]
            plotted = ax.imshow(field.real, vmin=0, vmax=6, origin="lower", cmap="viridis",
                                interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if case == 0:
                ax.set_title(("Truth", "Coupled point GN", "No feedback GN", "Full GN", "Full CIE")[col])
            if col == 0:
                ax.set_ylabel(("Double / open", "Double / PEC", "Ridge / open", "Ridge / PEC")[case])
    fig.colorbar(plotted, ax=axes, shrink=.8, label="Real permittivity contrast")
    fig.savefig(out / "tm_material_maps.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = tm_rows() + te_rows() + three_rows()
    ref = {group_keys(r): r for r in rows if reference(r) and r["status"] == "scored"}
    grouped = defaultdict(list)
    for row in rows:
        group = group_keys(row)
        goal = ref.get(group)
        hit = joint_gate(row["trace"], goal)
        row["gate_reference_front"] = goal["front"] if goal is not None else None
        row["gate_reached"] = bool(hit)
        for metric in ("wall_s", "g_mvp", "lu", "rhs_fwd", "rhs_adj"):
            row[f"gate_{metric}"] = None if hit is None else hit[metric]
        grouped[group].append(row)
    write_csv(args.out / "per_object.csv", rows)
    make_graph(args.out, rows)
    tm_material_maps(args.out)
    (RUN / "normalized_traces.json").write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    print(f"{len(rows)} rows across {len(grouped)} distinct matched condition groups")


if __name__ == "__main__":
    main()
