"""Follow the frozen comparison at the level of the six independent targets."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
METRICS = {
    "rel_l2": -1,
    "iou": 1,
    "h1_clean_rms_over_sigma": -1,
    "h2_clean_rms_over_sigma": -1,
    "h1_clean_norm": -1,
    "h2_modulated_rel_l2": -1,
    "inside_rel_l2": -1,
    "bg_rms_error": -1,
}


def read_csv(name):
    with (EVIDENCE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (EVIDENCE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def equal_trace(keys):
    """Compare spectrum shape after equalizing total whitened squared gain."""
    diagnostics = []
    with np.load(EVIDENCE / "pareto_spectra.npz", allow_pickle=False) as spectra:
        for snr in (70, 80):
            singular = [spectra[f"{key}__switch_{snr}"] for key in keys]
            norms = [np.linalg.norm(row) for row in singular]
            for key, row, norm in zip(keys, singular, norms):
                normalized = row * min(norms) / norm
                diagnostics.append({
                    "design_id": key,
                    "snr_db": snr,
                    "frobenius_norm": float(norm),
                    "equal_trace_logdet": float(np.log1p(normalized**2).sum()),
                    "equal_trace_rank": int(np.count_nonzero(normalized >= 1)),
                    "top_squared_fraction": float((row[0] / norm)**2),
                    "participation_ratio_of_squared_spectrum": float(norm**4 / np.sum(row**4)),
                })
    return diagnostics


def median(rows, column):
    return float(np.median([float(row[column]) for row in rows]))


def paired_main(rows, keys):
    output = []
    for snr in (70, 80):
        subset = [row for row in rows if int(row["snr_db"]) == snr]
        lookup = {(row["design_id"], row["object"]): row for row in subset}
        objects = sorted({row["object"] for row in subset})
        if len(objects) != 6 or len(lookup) != len(subset) or len(subset) != len(keys) * 6:
            raise ArithmeticError(f"Unexpected pairing at {snr} dB")
        for candidate in keys[2:]:
            for metric, direction in METRICS.items():
                trial = np.array([float(lookup[candidate, obj][metric]) for obj in objects])
                baseline = np.array([[float(lookup[key, obj][metric]) for obj in objects] for key in keys[:2]])
                each = np.r_[baseline, (direction * np.max(direction * baseline, axis=0))[None]]
                labels = [*keys[:2], "better baseline per target"]
                for label, control in zip(labels, each):
                    advantage = direction * (trial - control)
                    leave_one_out = [float(np.median(np.delete(advantage, i))) for i in range(len(objects))]
                    output.append({
                        "design_id": candidate, "comparator": label, "snr_db": snr, "metric": metric,
                        "wins": int(np.count_nonzero(advantage > 1e-12)),
                        "ties": int(np.count_nonzero(abs(advantage) <= 1e-12)),
                        "independent_targets": len(objects),
                        "median_advantage": float(np.median(advantage)),
                        "omit_one_min_median_advantage": min(leave_one_out),
                        "omit_one_max_median_advantage": max(leave_one_out),
                    })
    return output


def summarize_groups(rows):
    output = []
    grouping = sorted({(row["design_id"], int(row["snr_db"]), int(row["phase_deg"])) for row in rows})
    fields = [*METRICS, "h1_noisy_norm", "h2_noisy_modulated_rel_l2", "inside_bias",
              "h1_contrast_rms", "h2_centered_contrast_rms", "volume_ratio",
              "fit_wall_seconds", "fit_nfev", "train_rms"]
    for design, snr, phase in grouping:
        group = [row for row in rows if row["design_id"] == design
                 and (int(row["snr_db"]), int(row["phase_deg"])) == (snr, phase)]
        if len(group) != 6 or len({row["object"] for row in group}) != 6:
            raise ArithmeticError(f"Unexpected target count at {design}/{snr}/{phase}")
        output.append({"design_id": design, "snr_db": snr, "phase_deg": phase,
                       **{field: median(group, field) for field in fields}})
    return output


def register(rows, phase_control_ids):
    output = []
    for row in rows:
        base = row["observation_id"]
        path = "phase_control" if row["design_id"] in phase_control_ids else "inverse"
        cache = f".artifacts/{HERE.name}/{path}/{row['design_id']}"
        common = {
            "object": row["object"], "fixture": row["design_id"], "condition": row["condition"],
            "parent_cohort": "V6.1 pmpc09_3d, six previously exposed continuous synthetic dielectrics",
            "array_index": row["index"],
        }
        output.append({"observation_id": base, "frequency_ghz": "3.00", "use": "fit",
                       "source": f"{cache}/legal.npz:{row['condition']}_raw", **common})
        for tag, freq in (("h1", "3.00"), ("h2", "3.36")):
            output.append({"observation_id": f"{base}/{tag}", "frequency_ghz": freq, "use": "offline score",
                           "source": f"{cache}/sealed.npz:{tag}_raw", **common})
    return output


def main():
    frozen = json.loads((EVIDENCE / "selected_candidates.json").read_text())
    keys = [row["id"] for row in frozen["baselines"] + frozen["candidates"]]
    main_rows = read_csv("optimal_cavity_3d_scores.csv")
    phase_rows = read_csv("phase_robustness_comparison.csv")
    control = EVIDENCE / "mid_q_phase_control.csv"
    additional = read_csv(control.name) if control.is_file() else []
    write_csv("equal_trace_spectra.csv", equal_trace(keys))
    write_csv("paired_main_advantage.csv", paired_main(main_rows, keys))
    write_csv("score_medians.csv", summarize_groups(main_rows + phase_rows + additional))
    write_csv("observations.csv", register(main_rows + phase_rows + additional,
                                          {row["design_id"] for row in additional}))


if __name__ == "__main__":
    main()
