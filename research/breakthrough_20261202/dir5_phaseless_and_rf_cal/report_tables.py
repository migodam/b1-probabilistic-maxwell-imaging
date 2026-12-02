"""Format the scored medians for the Dir5 Chinese report."""
import csv
from pathlib import Path

from common_dir5 import HERE

NAMES = {
    "phaseless_csi": "Phaseless CSI", "phaseless_dbim": "Phaseless DBIM", "phaseless_hard_cie": "Phaseless Hard CIE",
    "phaseless_som": "Phaseless SOM", "phaseless_soft_cie": "Soft-Visible CIE",
    "phaseless_soft_cie_amplitude": "显式估相 Soft CIE", "coherent_dbim": "相干 DBIM",
    "reference_dbim": "三功率 + DBIM", "reference2_dbim": "带包络两功率 + DBIM",
    "one_nominal": "单态名义漂移", "one_offdiag": "单态离对角", "two_50": "无并联 + 50 Ω",
    "two_15": "无并联 + 15 Ω", "three": "三态均值", "one_oracle": "单态真漂移",
}
MODES = {"total": "总场", "scattered": "散射", "coherent": "相干",
         "reference_total": "总场", "reference_scattered": "散射",
         "reference2_total": "总场", "reference2_scattered": "散射"}


def records(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value, digits=3):
    if not value and value != 0:
        return "—"
    x = float(value)
    if 0 < abs(x) < .5 * 10**(-digits):
        return f"{x:.1e}"
    return f"{x:.{digits}f}"


def table(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows)) + "\n"


def synthetic(root, group):
    summary = [row for row in records(root / "synthetic_results/summary.csv") if row["group"] == group]
    header = ["输入", "方法", "全图 L2", "内部 L2", "背景 L2", "IoU",
              "未见源 幅／复", "未见收 幅／复", "CPU 秒", "墙钟秒", "FFT／LU"]
    rows = []
    for record in summary:
        values = [num(record[field]) for field in ("l2", "inside_l2", "background_l2", "iou")]
        source = "／".join(num(record[f"source_scatter_{word}"]) for word in ("amplitude", "complex"))
        receiver = "／".join(num(record[f"receiver_scatter_{word}"]) for word in ("amplitude", "complex"))
        ops = "／".join(num(record[field], 0) for field in ("count_fft_transforms", "count_lu_factorizations"))
        rows.append([MODES[record["mode"]], NAMES[record["arm"]], *values, source, receiver,
                     num(record["total_cpu_s"], 2), num(record["total_wall_s"], 2), ops])
    return table(header, rows)


def rf(root, count):
    summary = [row for row in records(root / "rf_results/summary.csv") if row["count"] == str(count)]
    fields = ("antenna_recovery_over_target", "l2", "inside_l2", "background_l2", "iou",
              "probe_scatter_amplitude", "probe_scatter_complex", "probe_total_complex", "cpu_s", "wall_s")
    return table(["标称噪声", "开关与对照", "阻抗误差／信号", "全图 L2", "内部 L2", "背景 L2", "IoU",
                  "留出散射幅", "留出散射复", "留出总场复", "CPU 秒", "墙钟秒"],
                 [[record["noise_percent"] + "%", NAMES[record["arm"]], *(num(record[key]) for key in fields)]
                  for record in summary])


def fill(source, root=HERE):
    for key, value in (("AUST", synthetic(root, "austria")), ("FRESH", synthetic(root, "fresh16")),
                       ("RF24", rf(root, 24))):
        source = source.replace(f"<!-- TABLE_{key} -->", value.rstrip())
    return source


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_source", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "REPORT_DIR5_ZH.md")
    args = parser.parse_args()
    args.out.write_text(fill(args.report_source.read_text(encoding="utf-8")), encoding="utf-8")
