"""Join the frozen 12-second reruns to the unchanged 2- and 4-second records."""
import csv
from pathlib import Path

from gates import rows, metric, sanitize


HERE = Path(__file__).resolve().parent
FIELDS = ("inside", "whole", "background", "iou", "holdout_clean", "holdout_innovation",
          "raw_relative_fit", "selected_wall_seconds", "cpu_seconds", "wall_seconds",
          "independent_d_projected_gradient", "independent_chi_raw_projected_gradient")


def main():
    official = rows(HERE / "independent_metrics.csv")
    extra = [row for row in rows(HERE / "long12_metrics.csv") if float(row["budget_seconds"]) == 12]
    keys = {(r["observation_id"], r["method"]) for r in extra}
    if len(keys) != 28:
        raise ValueError(f"expected four fixed conditions by seven core arms, found {len(keys)}")
    official = [row for row in official if (row["observation_id"], row["method"]) in keys]
    out = {}
    for row in official + extra:
        case_id, arm = row["observation_id"], row["method"]
        stage = int(float(row["budget_seconds"]))
        pair = out.setdefault((case_id, arm), dict(observation_id=case_id, method=arm))
        pair.update({f"{name}_{stage}s": sanitize(metric(row, name)) for name in FIELDS})
        pair[f"stop_{stage}s"] = row["stop_reason"]
    if any(len(row) != 2 + 3 * (len(FIELDS) + 1) for row in out.values()):
        raise ValueError("missing paid prefix at 2, 4, or 12 seconds")
    with (HERE / "long_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(out.values()))))
        writer.writeheader()
        writer.writerows(out.values())


if __name__ == "__main__":
    main()
