"""Combine the circuit, procurement and same-object switch evidence for the study ledger."""

from argparse import ArgumentParser
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
STAGES = ("phase_b", "phase_b_six", "phase_b_wide")


def read(path):
    return json.loads(path.read_text())


def scalar(value):
    if not value:
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return float(value)
    except ValueError:
        return value


def table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [{k: scalar(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def stage_summary(folder, baseline):
    rows = table(folder / "object_metrics.csv")
    conditions = read(folder / "contract.json")
    rank = read(folder / "ranks.json")
    statistics = read(folder / "metrics.json")
    for name, variants in statistics.items():
        participants = [r for r in rows if r["condition"] == name]
        matches = [(r, baseline[r["independent_object_id"]]) for r in participants]
        matches.sort(key=lambda pair: pair[0]["independent_object_id"])
        names = ("rel_l2", "iou", "h1_clean_norm", "h2_clean_norm")
        variants["paired_vs_fixed"] = {
            k: {"median_delta": median(a[k] - b[k] for a, b in matches),
                "wins": sum(a[k] > b[k] if k == "iou" else a[k] < b[k] for a, b in matches),
                "independent_pairs": len(matches)} for k in names
        }
        variants["all_four_better"] = sum(all(a[k] > b[k] if k == "iou" else a[k] < b[k] for k in names)
                                          for a, b in matches)
        variants["enrolled_unique"] = len({a["independent_object_id"] for a, _ in matches})
        variants["score_scope"] = "common parent H1/H2 with clean contrast denominator"
        own_h2 = [a["h2_switch_clean_norm"] for a, _ in matches if a.get("h2_switch_clean_norm") is not None]
        if own_h2:
            variants["vendor_loaded_held_h2"] = {"median_clean_norm": median(own_h2), "samples": len(own_h2),
                                                  "reference": "separate held raw codes with vendor load at H2"}
    return {"scope": folder.name, "independent_objects": sorted({r["independent_object_id"] for r in rows}),
            "nominal_contract": conditions, "ranks": rank, "median_and_pairs": statistics, "scores": rows}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--hardware", type=Path, default=OUT / "hardware")
    p.add_argument("--write", type=Path, default=HERE / "MVP_BENCH.json")
    args = p.parse_args()
    root = args.hardware.resolve()
    baseline = {r["independent_object_id"]: r for r in table(root / "phase_b/object_metrics.csv")
                if r["condition"] == "p4_fixed_50ohm"}
    if len(baseline) != 6:
        raise ValueError("Missing independent primary fixed controls")
    bom = table(HERE / "MVP_HARDWARE_BOM.csv")
    fees = {k: sum((Decimal(str(r["extended_budget_usd"])) for r in bom if r["phase"] == k), Decimal(0))
            for k in ("A", "B")}
    a = read(root / "phase_a.json")
    outputs = {"citation_scope": "Synthetic circuit and full-wave study; no measured units delivered.",
               "phase_a": a,
               "phase_b": {name: stage_summary(root / name, baseline) for name in STAGES},
               "device_networks": read(root / "switch_networks.json"),
               "budget_usd": {**{k: float(v) for k, v in fees.items()}, "total": float(sum(fees.values()))},
               "quote_status": "Conditional list-price and shop ceilings; delivery / invoice / bench reception unverified.",
               "bom": bom,
               "units": {"rel_l2": "relative continuous material L2", "iou": "volume overlap",
                         "h1_clean_norm": "prediction bias RMS / RMS of clean target minus empty signal",
                         "h2_noisy_norm": "held noisy RMS / RMS of clean target minus empty signal",
                         "seconds": "measured fit wall time", "acquisition_seconds": "emulated VNA dwell contract"}}
    args.write.write_text(json.dumps(outputs, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print("Phase A rows", len(a["rows"]), "Phase B endpoints",
          sum(len(o["scores"]) for o in outputs["phase_b"].values()), "USD", outputs["budget_usd"])


if __name__ == "__main__":
    main()

