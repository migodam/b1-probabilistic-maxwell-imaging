"""Summarize sealed Track 3 scores with paired, independent-object bootstrap."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from inputs_track3 import FRESH_IDS, FRESNEL_IDS, LARGE_IDS, PART1_IDS, tap

BASELINES = ("hard_cie", "soft_cie", "nie", "som", "dbim")
DISPLAY_METRICS = {
    "training", "material_nrmse", "interior_nrmse", "background_peak_rms", "iou",
    "component_count_abs_error", "hole_count_abs_error", "recovery",
    "hold_source", "hold_receiver", "hold_source_and_receiver",
    "hold_receiver_pair_complement",
}
DETAIL_FIELDS = ("queue", "source_index", "id", "object_id", "target", "baseline", "metric",
                 "target_value", "baseline_value", "improvement")
PAIRS_RECEIVER_COMPLEMENT = frozenset(tap.R13_R14_PAIR_IDS[1::2])
FIELD_SPLITS = {
    "hold_source": set(FRESNEL_IDS + LARGE_IDS),
    "hold_receiver": set(FRESNEL_IDS),
    "hold_source_and_receiver": set(PART1_IDS + FRESH_IDS),
    "hold_receiver_pair_complement": PAIRS_RECEIVER_COMPLEMENT,
    "clean_source": set(LARGE_IDS),
    "clean_source_and_receiver": set(PART1_IDS + FRESH_IDS),
}


@dataclass(frozen=True)
class Metric:
    name: str
    direction: int
    domain: str = "all"

    @property
    def better(self):
        return "higher" if self.direction > 0 else "lower"


METRICS = (
    Metric("training", -1), Metric("training_phi", -1),
    Metric("material_nrmse", -1, "material"), Metric("interior_nrmse", -1, "material"),
    Metric("background_peak_rms", -1, "material"), Metric("iou", 1, "material"),
    Metric("support_relative_area_abs", -1, "material"),
    Metric("component_count_abs_error", -1, "material"),
    Metric("hole_count_abs_error", -1, "material"),
    Metric("component_count_match", 1, "material"), Metric("hole_count_match", 1, "material"),
    Metric("hole_iou", 1, "material"), Metric("recovery", 1, "material"),
    *(Metric(name, -1, "holdout") for name in FIELD_SPLITS),
    Metric("cpu_s", -1), Metric("wall_s", -1),
)


@dataclass(frozen=True)
class Condition:
    source: int
    id: str
    object_id: str
    rows: dict


def _number(row, name):
    value = row.get(name)
    if value is None or value == "":
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _object_id(key):
    if key in tap.AUSTRIA_IDS:
        return "Austria_template"
    if key in FRESNEL_IDS:
        return key.rsplit("__", 1)[0].rsplit("_", 1)[0]
    if key in LARGE_IDS:
        return key
    return key.split("__", 1)[0]


def _arm_status(row):
    return (row.get("status") or "missing_status") if row is not None else "missing_arm_row"


def _selected(row):
    return _arm_status(row) == "selected"


def _physically_scored(row):
    return (_selected(row) and _number(row, "training") is not None
            and str(row.get("numerically_qualified", "")).lower() not in {"0", "false", "no"})


def _metric_value(row, name):
    if not _physically_scored(row):
        return None
    if name == "support_relative_area_abs":
        raw = _number(row, "support_relative_area")
        return abs(raw) if raw is not None else None
    if name.startswith("component_count_") or name.startswith("hole_count_"):
        token = "components" if name.startswith("component") else "holes"
        true, pred = (_number(row, f"{which}_{token}") for which in ("true", "predicted"))
        if true is None or pred is None:
            return None
        error = abs(pred-true)
        return float(error == 0.) if name.endswith("_match") else error
    return _number(row, name)


def _cohort(key):
    if key in PART1_IDS:
        return "part1"
    if key in FRESH_IDS:
        return "fresh20"
    if key in tap.AUSTRIA_IDS:
        return "austria"
    if key in FRESNEL_IDS:
        return "fresnel2001" if key in tap.FRESNEL_2001_IDS else "fresnel2005"
    if key in LARGE_IDS:
        return "large6" if key.endswith("__6l") else "large8"
    if key in tap.PAIRED_APERTURE_IDS or key in tap.R13_IDS + tap.R14_IDS:
        return "history96"
    return "other"


def parse_scores(specifications, split_cohort=False):
    """Within one CSV each ID identifies one physical view; separate files are distinct views."""
    queues = defaultdict(list)
    sources = []
    identities = defaultdict(set)
    for ordinal, spec in enumerate(specifications):
        queue, sep, filename = spec.partition("=")
        if not sep or not queue or not filename:
            raise ValueError(f"Expected QUEUE=PATH, got {spec!r}")
        path = Path(filename).resolve()
        if any(row["path"] == str(path) for row in sources):
            raise ValueError(f"Scores repeated on command line: {path}")
        by_view = defaultdict(dict)
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not {"id", "method", "status"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: expected id, method and status columns")
            for row in reader:
                key, arm = row["id"], row["method"]
                group = by_view[key]
                if not key or not arm or arm in group:
                    raise ValueError(f"{path}: missing or duplicated condition/method at {key}/{arm}")
                group[arm] = row
                if row.get("object_id"):
                    identities[key].add(row["object_id"])
        if not by_view:
            raise ValueError(f"{path}: scores contain no planned conditions")
        for key, arms in by_view.items():
            metadata = {name: {row[name] for row in arms.values() if row.get(name)}
                        for name in ("object_id", "mode", "shape", "budget_s")}
            if any(len(values) > 1 for values in metadata.values()):
                raise ValueError(f"{path}: {key} has inconsistent identities, grids, modes or budgets")
            queue_name = f"{queue}/{_cohort(key)}" if split_cohort else queue
            queues[queue_name].append((ordinal, key, arms))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sources.append({"queue": queue, "path": str(path), "sha256": digest, "condition_rows": len(by_view)})
    inconsistent = [key for key, ids in identities.items() if len(ids) > 1]
    if inconsistent:
        raise ValueError(f"Independent object IDs differ across studies: {inconsistent}")
    return {
        queue: tuple(Condition(source, key, next(iter(identities[key]), _object_id(key)), rows)
                     for source, key, rows in views)
        for queue, views in queues.items()
    }, sources


def _eligible(condition, metric):
    if metric.domain == "holdout":
        return condition.id in FIELD_SPLITS[metric.name] or any(
            _number(row, metric.name) is not None for row in condition.rows.values())
    if metric.domain == "material":
        return condition.id not in FRESNEL_IDS
    return True


def coverage(queue, conditions, arm):
    objects = {entry.object_id for entry in conditions}
    flags = Counter(_arm_status(entry.rows.get(arm)) for entry in conditions)
    stopped = Counter(row.get("stop_reason") or "unspecified" for entry in conditions
                      if (row := entry.rows.get(arm)) is not None)
    totals = Counter(entry.object_id for entry in conditions)
    complete = Counter(entry.object_id for entry in conditions if _physically_scored(entry.rows.get(arm)))
    paid_rows = [entry.rows[arm] for entry in conditions if arm in entry.rows]
    paid_cpu = [_number(row, "cpu_s") for row in paid_rows]
    paid_wall = [_number(row, "wall_s") for row in paid_rows]
    holdout_failures = sum(bool(row.get("heldout_error")) for entry in conditions
                           if _selected(row := entry.rows.get(arm)))
    return {
        "queue": queue, "method": arm, "planned_conditions": len(conditions), "planned_objects": len(objects),
        "selected_conditions": flags.get("selected", 0), "endpoint_scored_conditions": sum(complete.values()),
        "unselected_conditions": len(conditions) - flags.get("selected", 0),
        "selected_endpoint_unscored": flags.get("selected", 0) - sum(complete.values()),
        "heldout_error_conditions": holdout_failures, "any_endpoint_scored_objects": len(complete),
        "all_endpoints_scored_objects": sum(complete[o] == total for o, total in totals.items()),
        "cpu_seconds_paid_total": sum(value for value in paid_cpu if value is not None),
        "cpu_receipt_conditions": sum(value is not None for value in paid_cpu),
        "wall_seconds_paid_total": sum(value for value in paid_wall if value is not None),
        "wall_receipt_conditions": sum(value is not None for value in paid_wall),
        "status_counts": json.dumps(dict(flags), sort_keys=True),
        "stop_reason_counts": json.dumps(dict(stopped), sort_keys=True),
    }


def absolute(queue, eligible, all_conditions, arm, metric):
    values, planned = defaultdict(list), Counter(entry.object_id for entry in eligible)
    for entry in eligible:
        value = _metric_value(entry.rows.get(arm), metric.name)
        if value is not None:
            values[entry.object_id].append(value)
    by_object = [mean(seq) for seq in values.values()]
    return {
        "queue": queue, "method": arm, "metric": metric.name, "better": metric.better,
        "planned_conditions": len(all_conditions), "planned_objects": len({e.object_id for e in all_conditions}),
        "eligible_conditions": len(eligible), "eligible_objects": len(planned),
        "scored_conditions": sum(len(seq) for seq in values.values()), "scored_objects": len(by_object),
        "fully_scored_objects": sum(len(values[obj]) == count for obj, count in planned.items()),
        "median_object_mean": median(by_object) if by_object else None,
        "mean_object_mean": mean(by_object) if by_object else None,
    }


def _bootstrap_interval(improvements, draws, seed):
    if len(improvements) < 2:
        return None, None
    values = np.asarray(improvements, dtype=np.float64)
    random = np.random.default_rng(seed)
    means = np.empty(draws)
    for begin in range(0, draws, 1024):
        end = min(draws, begin + 1024)
        rows = random.integers(len(values), size=(end-begin, len(values)))
        means[begin:end] = values[rows].mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, (.025, .975)))


def paired(queue, eligible, all_conditions, target, baseline, metric, *, draws, seed):
    values, details = defaultdict(list), []
    totals = Counter(entry.object_id for entry in eligible)
    route_pairs = sum(
        _physically_scored(entry.rows.get(target)) and _physically_scored(entry.rows.get(baseline))
        for entry in all_conditions
    )
    missing_left = missing_right = missing_both = 0
    for entry in eligible:
        after = _metric_value(entry.rows.get(target), metric.name)
        before = _metric_value(entry.rows.get(baseline), metric.name)
        if after is None or before is None:
            missing_both += after is None and before is None
            missing_left += after is None and before is not None
            missing_right += before is None and after is not None
            continue
        improvement = metric.direction*(after-before)
        values[entry.object_id].append((after, before, improvement))
        details.append({"queue": queue, "source_index": entry.source, "id": entry.id,
                        "object_id": entry.object_id, "target": target, "baseline": baseline,
                        "metric": metric.name, "target_value": after, "baseline_value": before,
                        "improvement": improvement})
    ordered = [values[obj] for obj in sorted(values)]
    improvements = [mean(d for _, _, d in rows) for rows in ordered]
    low, high = _bootstrap_interval(improvements, draws, seed)
    eps = 1e-12
    wins = sum(d > eps for d in improvements)
    losses = sum(d < -eps for d in improvements)
    return {
        "queue": queue, "target": target, "baseline": baseline, "metric": metric.name, "better": metric.better,
        "planned_conditions": len(all_conditions), "planned_objects": len({e.object_id for e in all_conditions}),
        "paired_endpoints": route_pairs, "eligible_conditions": len(eligible), "eligible_objects": len(totals),
        "paired_conditions": len(details), "paired_objects": len(ordered),
        "fully_paired_objects": sum(len(values[obj]) == total for obj, total in totals.items()),
        "missing_target_only": missing_left, "missing_baseline_only": missing_right, "missing_both": missing_both,
        "paired_target_mean": mean(mean(a for a, _, _ in rows) for rows in ordered) if ordered else None,
        "paired_baseline_mean": mean(mean(b for _, b, _ in rows) for rows in ordered) if ordered else None,
        "improvement_mean": mean(improvements) if improvements else None,
        "improvement_ci95_lower": low, "improvement_ci95_upper": high,
        "wins": wins, "ties": len(improvements) - wins - losses, "losses": losses,
    }, details


def write_csv(file, rows):
    fields = tuple(rows[0]) if rows else DETAIL_FIELDS
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def summary_markdown(method_rows, absolute_rows, paired_rows, draws, seed):
    lines = [
        "# Track 3 配对统计", "",
        "先按独立材料或实物对条件求平均，再计算对象间统计量。配对方向统一为正值有利于目标方法。",
        f"95% 区间用独立对象有放回抽样，固定随机种子 {seed}，{draws:,} 次。单对象只列点估计。",
        "对象或条件未完成时保留在计划分母。连续指标只用可评分结果，覆盖率与结果一起解读。",
        "", "## 完成情况", "",
        "| 队列 | 方法 | 已评分条件 / 计划 | 全条件已评分对象 / 计划 | 留出评分错误 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in method_rows:
        lines.append(f"| {row['queue']} | {row['method']} | {row['endpoint_scored_conditions']}/{row['planned_conditions']} | "
                     f"{row['all_endpoints_scored_objects']}/{row['planned_objects']} | {row['heldout_error_conditions']} |")
    lines.extend(("", "## 绝对指标", "",
                  "| 队列 | 方法 | 指标 | 组内对象均值的中位数 | 已评分对象 / 适用 |",
                  "| --- | --- | --- | ---: | ---: |"))
    for row in absolute_rows:
        if row["metric"] not in DISPLAY_METRICS or not row["eligible_conditions"]:
            continue
        lines.append(f"| {row['queue']} | {row['method']} | {row['metric']} | {_fmt(row['median_object_mean'])} | "
                     f"{row['scored_objects']}/{row['eligible_objects']} |")
    lines.extend(("", "## 配对改进", "",
                  "| 队列 | 目标方法 | 对照 | 指标 | 平均改进 | 95% 区间 | 已配对对象 / 适用 | 胜／平／负 |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"))
    for row in paired_rows:
        if row["metric"] not in DISPLAY_METRICS or not row["eligible_conditions"]:
            continue
        low, high = row["improvement_ci95_lower"], row["improvement_ci95_upper"]
        interval = "—" if low is None else f"[{_fmt(low)}, {_fmt(high)}]"
        lines.append(f"| {row['queue']} | {row['target']} | {row['baseline']} | {row['metric']} | "
                     f"{_fmt(row['improvement_mean'])} | {interval} | {row['paired_objects']}/{row['eligible_objects']} | "
                     f"{row['wins']}/{row['ties']}/{row['losses']} |")
    lines.extend(("", "逐条件的有符号差值、适用条件和各失败类别见同目录 CSV。", ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", metavar="QUEUE=PATH", action="append", required=True)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--baseline", action="append", help="Defaults to Hard-CIE, Soft-CIE, NIE, SOM and DBIM")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-cohort", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026120103)
    args = parser.parse_args()
    targets = tuple(dict.fromkeys(args.target))
    baselines = tuple(dict.fromkeys(args.baseline or BASELINES))
    if not 1 <= len(targets) <= 2 or set(targets) & set(baselines) or args.draws < 1000 or args.seed < 0:
        parser.error("Provide one or two distinct targets, disjoint baselines, ≥1000 draws and a nonnegative seed")
    try:
        queue_views, sources = parse_scores(args.scores, args.split_cohort)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    methods, all_coverage, absolutes, pairs, conditions = (*targets, *baselines), [], [], [], []
    for queue, views in queue_views.items():
        all_coverage.extend(coverage(queue, views, arm) for arm in methods)
        for metric in METRICS:
            applicable = tuple(entry for entry in views if _eligible(entry, metric))
            absolutes.extend(absolute(queue, applicable, views, arm, metric) for arm in methods)
            for target, baseline in product(targets, baselines):
                row, details = paired(queue, applicable, views, target, baseline, metric,
                                      draws=args.draws, seed=args.seed)
                pairs.append(row)
                conditions.extend(details)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("coverage", all_coverage), ("absolute", absolutes),
                       ("paired", pairs), ("paired_conditions", conditions)):
        write_csv(args.out/f"{name}.csv", rows)
    (args.out/"SUMMARY.md").write_text(summary_markdown(all_coverage, absolutes, pairs, args.draws, args.seed))
    provenance = {"sources": sources, "targets": targets, "baselines": baselines,
                  "seed": args.seed, "draws": args.draws, "split_cohort": args.split_cohort}
    (args.out/"STATS_INPUTS.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
