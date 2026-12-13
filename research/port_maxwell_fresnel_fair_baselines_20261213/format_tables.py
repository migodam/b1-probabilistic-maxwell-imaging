"""Write the bilingual replacement Table 6 from the checked scorecard."""

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = {"cie": "3D FFT-CIE-I", "tsom": "3D FFT-TSOM", "cg": "Chaumet–Belkebir CG",
           "dbim_direct": "DBIM–LM 24³", "dbim_continuation": "DBIM–LM 12³→24³"}
SUBSPACE = ("cie", "tsom")


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (header, ("---",) * len(header), *rows)
    )


def score_cells(row):
    return (f"{row['tp24_rel_l2']:.2%}", f"{row['tp48_rel_l2']:.2%}",
            f"{row['contrast_rel_l2']:.4f}", f"{row['volume_iou']:.4f}",
            f"{row['original_vie_max']:.2g}")


def stage_steps(row):
    if row["endpoint"] == "archive210":
        coarse = row.get("stage1_steps")
        return f"{coarse}+{row['step']}" if coarse else str(row["step"])
    if row["method"] in SUBSPACE:
        return f"{row['step']}" if row["stage"] == 0 else f"{row['step'] - row['stage_step']}+{row['stage_step']}"
    return str(row["step"])


def budget_cells(row):
    archived = row["source"] == "archive"
    method = METHODS[row["method"]] + (" (archive / 归档)" if archived else "")
    time = "—" if archived else f"{row['candidate_elapsed_s']:.2f}"
    return (row["target"], method, stage_steps(row), time, *score_cells(row))


def terminal_cells(row):
    stop = {
        "schedule_completed": "Stage tolerances / 阶段容差",
        "schedule_with_iteration_limit": "Stage cap / 阶段触顶",
        "fit_and_material_stability": "Fit and material stable / 拟合与材料稳定",
        "iteration_limit": "Iteration cap / 迭代上限",
        "no_projected_frozen_decrease": "No projected decrease / 投影步无下降",
        "projected_frozen_stationary": "Projected stationary point / 投影驻点",
        "original_state_or_frozen_operator_failure": "State/update failure / 状态或更新失败",
    }
    return (row["target"], METHODS[row["method"]], stage_steps(row),
            f"{row['fit_wall_seconds']:.2f}", *score_cells(row), stop.get(row["stop"], row["stop"]))


def report_tables(scorecard):
    assert not scorecard["archive_only"]
    rows = scorecard["scores"]
    indexed = {(r["target_id"], r["method"], r["endpoint"]): r for r in rows}
    budget, terminal = [], []
    for target in ("target-01", "target-03"):
        for method in METHODS:
            endpoint = "archive210" if method.startswith("dbim") else "budget210"
            budget.append(budget_cells(indexed[target, method, endpoint]))
            if endpoint == "budget210":
                terminal.append(terminal_cells(indexed[target, method, "terminal"]))
    metrics = ("TP 24³", "TP 48³", "χ Rel-L2", "Volume IoU / 体积交并比", "VIE residual / 残差")
    common = ("Target / 实物", "Method / 方法", "Steps / 更新数")
    return "\n\n".join((
        "### Table 6(a). 210 s material checkpoints / 210 秒内的材料端点",
        table((*common, "Checkpoint s / 封存秒", *metrics), budget),
        "### Table 6(b). Terminal rerun estimates / 完整复跑端点",
        table((*common, "Fit wall s / 全程秒", *metrics, "Stop / 停机"), terminal),
    ))


def timing_table(scorecard):
    rows = []
    for record in scorecard["dbim_timing"]:
        coarse = record["coarse_steps"]
        steps = f"{coarse}+{record['step']}" if coarse is not None else str(record["step"])
        rows.append((METHODS[record["method"]], steps, f"{record['candidate_elapsed_s']:.2f}",
                     f"{record['fit_wall_seconds']:.2f}", f"{record['audit_elapsed_s']:.2f}",
                     *score_cells(record)))
    return table(("TwoCubes, same T4 / 同机", "Steps / 更新数", "Checkpoint s / 封存秒",
                  "Fit wall s / 拟合秒", "Audit s / 核验秒", "TP 24³", "TP 48³", "χ Rel-L2",
                  "Volume IoU / 体积交并比", "VIE residual / 残差"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", nargs="?", type=Path, default=HERE / "evidence/scorecard.json")
    args = parser.parse_args()
    scorecard = json.loads(args.scorecard.read_text())
    print(report_tables(scorecard))
    if scorecard["dbim_timing"]:
        print("\n### DBIM–LM timing check on the same T4 / 同机计时复查\n")
        print(timing_table(scorecard))
