"""Restore legacy tables and summarize the sealed classical comparisons."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "report_for_prof_chen" / "port_maxwell_active_calibration_report.tex"
W2 = ROOT.parent / "w2_classical_graft"
FISHER = ROOT.parent / "report_revision" / "fisher"
TABLE = re.compile(r"\\begin\{table(\*?)\}.*?\\end\{table\1\}", flags=re.S)
LABELS = {
    "tab:state_hierarchy": "table_i_protocols",
    "tab:regimes": "table_ii_regimes",
    "tab:cold": "table_iii_initialization",
    "tab:imaging_8port": "table_iv_eight_port",
    "tab:w2_matrix": "table_v_classical",
    "tab:dbim_ablation": "table_vi_austria",
    "tab:w3_learning": "table_vii_learning",
}
PUBLISHED_EDIT = {
    r"Prop.~\ref{prop:broadband}": r"Appendix~\ref{app:five}",
    "Robust, broadband, physically realizable sufficient construction": "Broadband sufficient construction with characterized states",
    "with optimal discrete sign-branch separation.": "with maximum squared-weight cut under the stated conductance constraint.",
}
CASES = {
    "pm2_001__nom": "Austria",
    "pm2_002__nom": "Shield",
    "pm2_003__nom": "Asymmetric",
    "pm2_004__nom": "Lossy",
}
SOLVERS = ("S1_DBIM_GN", "S2_TSOM", "S3_FFT_TSOM", "S4_CIE_NIE")
FRONTS = (
    ("F0_Legacy_StaleSOLT_IdealPt", "Legacy (stale calibration, point fields)"),
    ("F1_TwoStage_7State", "Seven-state shared-network plug-in"),
    ("F2_Native_5Plus1_RawJoint", r"Native $5+1$, immediate joint (original)"),
    ("F3_Oracle_ExactPort", "Known RF network and background"),
)
SCHEDULES = ("fixed_gls", "fisher15_gls", "joint", "freeze15")
METRICS = ("material_l2_relative", "support_iou", "holdout_raw_increment_relative_clean")


def read_rows(path):
    return json.loads(path.read_text())["rows"]


def average(rows):
    return tuple(mean(row[key] for row in rows) for key in METRICS)


def triplet(scores, *, percent=False):
    l2, iou, wave = scores
    wave_text = f"{100 * wave:.1f}" if percent else f"{wave:.3f}"
    return "$" + f"{l2:.3f} / {iou:.3f} / {wave_text}$"


def classical_rows():
    original = {
        (row["scenario_id"], row["front_end"], row["solver"]): row
        for row in read_rows(W2 / "graft_metrics.json") if row["scenario_id"] in CASES
    }
    expected = {(case, front, solver) for case in CASES for front, _ in FRONTS for solver in SOLVERS}
    if set(original) != expected:
        raise ValueError("The four-material integration matrix is incomplete.")
    updates = {
        (row["scenario_id"], row["solver"], row["arm"]): row
        for name in ("main_results.json", "split_results.json") for row in read_rows(FISHER / name)
        if ((row["solver"] == SOLVERS[0] and row["arm"] in SCHEDULES)
            or (row["solver"] == SOLVERS[2] and row["arm"] == "fixed_gls"))
    }
    expected = {(case, SOLVERS[0], schedule) for case in CASES for schedule in SCHEDULES}
    expected.update((case, SOLVERS[2], "fixed_gls") for case in CASES)
    if set(updates) != expected:
        raise ValueError("Missing paired DBIM or FFT-TSOM GLS results.")
    for (case, solver, schedule), row in updates.items():
        paired = original[case, FRONTS[2][0], solver]
        fields = ("observation_id", "holdout_observation_id", "material_box_real_imag", "consumed_state_ids")
        if row["offline_scoring_status"] != "OK" or any(row[key] != paired[key] for key in fields):
            raise ValueError(f"Unpaired result for {case}, {solver}, {schedule}.")
        if schedule == "joint" and any(abs(row[key] - paired[key]) > 1e-12 for key in METRICS):
            raise ValueError(f"Historical joint scores changed for {case}.")
    return original, updates


def integration_table(original, updates):
    lines = [
        r"\begin{table*}[!tp]",
        r"\centering",
        r"\caption{Sixteen-port differential imaging on four reference materials ($96^2$ forward, $32^2$ inverse). Entries give mean material Rel-$L_2$, support IoU, and 425-MHz raw-wave increment error, all as fractions. Fixed background GLS was evaluated with DBIM--GN and FFT-TSOM. Dashes indicate unevaluated solver-policy combinations. Other rows use the original solver-specific procedures. The known-network reference uses the exact simulated RF network and background.}",
        r"\label{tab:w2_matrix}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"RF calibration and field model & DBIM--GN & TSOM & FFT-TSOM & Shifted-state \\",
        r"\midrule",
    ]
    fixed_cells = [
        triplet(average([updates[case, solver, "fixed_gls"] for case in CASES]))
        if solver in (SOLVERS[0], SOLVERS[2]) else r"\textemdash"
        for solver in SOLVERS
    ]
    lines.append(r"\textbf{Native $5+1$, fixed background GLS} & " + " & ".join(fixed_cells) + r" \\")
    lines.append(r"\addlinespace[2pt]")
    for front, label in FRONTS:
        cells = [triplet(average([original[case, front, solver] for case in CASES])) for solver in SOLVERS]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join((*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""))


def schedule_table(updates):
    lines = [
        r"\begin{table*}[!tp]",
        r"\centering",
        r"\caption{Calibration-update comparison with Native $5+1$ DBIM--GN on the same four 16-port materials. Cells give material Rel-$L_2$, support IoU, and held-out 425-MHz wave error (\%). Both GLS policies share the initial background estimate. The Fisher policy holds it for 15 steps before constrained updates. The two algebraic starts either update immediately or hold the map for 15 steps and then update freely.}",
        r"\label{tab:dbim_ablation}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Material & Fixed background GLS & GLS + Fisher & Immediate joint & Freeze 15, then free \\",
        r"\midrule",
    ]
    for case, label in CASES.items():
        scores = [tuple(updates[case, SOLVERS[0], schedule][key] for key in METRICS) for schedule in SCHEDULES]
        lines.append(label + " & " + " & ".join(triplet(score, percent=True) for score in scores) + r" \\")
    lines.append(r"\midrule")
    means = [
        triplet(average([updates[case, SOLVERS[0], schedule] for case in CASES]), percent=True)
        for schedule in SCHEDULES
    ]
    lines.append(r"\textbf{Mean} & " + " & ".join(means) + r" \\")
    return "\n".join((*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""))


def restore_legacy_tables():
    seen = {"tab:w2_matrix", "tab:dbim_ablation"}
    for item in TABLE.finditer(SOURCE.read_text()):
        content = item[0]
        label, = re.findall(r"\\label\{([^}]+)\}", content)
        if label in seen:
            continue
        if label == "tab:regimes":
            content = content.replace(r"\begin{table*}[!t]", r"\begin{table*}[!tp]")
        for old, new in PUBLISHED_EDIT.items():
            content = content.replace(old, new)
        assert re.findall(r"\d+", content) == re.findall(r"\d+", item[0]), label
        (ROOT / "manuscript" / (LABELS[label] + ".tex")).write_text(content + "\n")
        seen.add(label)
    assert seen == LABELS.keys()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--classical-only", action="store_true", help="Write only Tables V and VI.")
    args = parser.parse_args()
    original, updates = classical_rows()
    if not args.classical_only:
        restore_legacy_tables()
    for label, content in (
        ("tab:w2_matrix", integration_table(original, updates)),
        ("tab:dbim_ablation", schedule_table(updates)),
    ):
        (ROOT / "manuscript" / (LABELS[label] + ".tex")).write_text(content)


if __name__ == "__main__":
    main()
