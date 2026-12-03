"""Typeset the nonlinear and load comparisons from saved numerical results."""
import json
from statistics import mean
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "ws1_gls_confounding_passivity"
SOURCE = RESULTS / "ws1_table_viii_results.json"
MATCHED_SOURCE = RESULTS / "table_viii_full_matched_results.json"
METHODS = {
    "F2_fixed_gls": "Fixed background GLS",
    "F2_fixed_gls_covprop": "Fixed GLS with predictive covariance",
    "F2_gls_fisher": "GLS with Fisher-constrained updates",
    "F2_immediate_joint": "Immediate joint updates",
    "F1_7state": "Seven-state shared-network plug-in",
    "Oracle": "Known RF error network",
}
BACKENDS = ("S1_DBIM_GN", "S2_TSOM", "S3_FFT_TSOM", "S4_CIE_NIE")
CONTENT = r"""
\begin{table*}[!tp]
\centering
\caption{Nonlinear imaging on five independent materials. Entries give mean material Rel-$L_2$, support IoU, and relative 425-MHz raw wave increment error in percent. All methods use the same 350-MHz noise realization, a 120-step limit, and a 90-s wall-time limit. The seven-state method uses one additional series standard. The known-network reference uses the exact simulated RF network and background at both frequencies. The split methods use the determined-current initialization from their own calibration. Table~\ref{tab:matched_calibration} compares the three GLS policies from the same start.}
\label{tab:strong_nonlinear}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
RF estimation & DBIM--GN & TSOM & FFT-TSOM & Shifted state \\
\midrule
@VALUES@
\bottomrule
\end{tabular}
\end{table*}
"""

MATCHED_CONTENT = r"""
\begin{table}[t]
\caption{Common-start comparison of three GLS policies. Entries give mean material Rel-$L_2$ and relative 425-MHz wave error in percent across eight conditions from five geometries. Each solver starts from the same map, material and current across the three policies.}
\label{tab:matched_calibration}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccc@{}}
\toprule
GLS policy & TSOM & FFT-TSOM & Shifted state \\
\midrule
@VALUES@
\bottomrule
\end{tabular}
\end{table}
"""


def write_matched_table():
    rows = json.loads(MATCHED_SOURCE.read_text())["rows"]
    lines = []
    for method, name in (
        ("F2_fixed_gls", "Fixed map"),
        ("F2_fixed_gls_covprop", "Propagate covariance"),
        ("F2_gls_fisher", "Fisher update"),
    ):
        cells = []
        for solver in BACKENDS[1:]:
            selected = [r for r in rows if r["method"] == method and r["solver"] == solver]
            assert len(selected) == len({r["scenario_id"] for r in selected}) == 8
            material = mean(r["material_l2_relative"] for r in selected)
            holdout = 100 * mean(r["holdout_raw_increment_relative_clean"] for r in selected)
            cells.append(f"{material:.4f} / {holdout:.2f}")
        lines.append(" & ".join([name, *cells]) + r" \\")
    (BASE / "manuscript" / "table_matched_calibration.tex").write_text(
        MATCHED_CONTENT.replace("@VALUES@", "\n".join(lines)).lstrip()
    )

LABEL_RANGE_CONTENT = r"""
\begin{table}[!t]
\centering
\caption{Median relative differential-admittance error (\%) at 425 MHz. Fifteen paired circuit trials per cell use reference wave noise $10^{-4}$ and six units of total acquisition time, divided equally among the acquisitions of each protocol. Baseline diagonal labels span $148$--$650\,\Omega$ with $220\,\Omega$ setting $g$. The wide loads span $25$--$350\,\Omega$ with $50\,\Omega$ setting $g$. Both protocols in each pair use the same scalar load and diagonal resistor limits.}
\label{tab:label_load_control}
\footnotesize
\begin{tabular}{@{}c rr rr@{}}
\toprule
 & \multicolumn{2}{c}{Baseline loads} & \multicolumn{2}{c}{Wide loads}\\
\cmidrule(lr){2-3} \cmidrule(l){4-5}
Ports & $5+1$ & $6+1$ & $5+1$ & $6+1$\\
\midrule
@VALUES@
\bottomrule
\end{tabular}
\end{table}
"""


def write_load_range_table():
    source = BASE / "ws4_envelope_and_audit" / "ws4_n64_scaling_and_envelope.json"
    data = json.loads(source.read_text())["remedies_425MHz_pcb"]
    protocols = (
        "5+1_baseline_eq", "6+1_grid_sameR_eq",
        "5+1_wideR_eq", "6+1_grid_wideR_eq",
    )
    rows = [{row["n"]: row["eq_budget_med_pct"] for row in data[key]["rows"]}
            for key in protocols]
    lines = [" & ".join([str(n), *(f"{scores[n]:.2f}" for scores in rows)]) + r" \\"
             for n in (4, 16, 64)]
    (BASE / "manuscript" / "table_label_range.tex").write_text(
        LABEL_RANGE_CONTENT.replace("@VALUES@", "\n".join(lines)).lstrip()
    )


if __name__ == "__main__":
    data = json.loads(SOURCE.read_text())
    indexed = {(r["method"], r["solver"]): r for r in data["summary_120"]}
    assert len(data["rows_120"]) == 8 * len(METHODS) * len(BACKENDS)
    assert len(indexed) == len(METHODS) * len(BACKENDS)
    lines = []
    for key, name in METHODS.items():
        values = []
        for solver in BACKENDS:
            r = indexed[key, solver]
            assert r["n_parents5"] == 5 and r["n_all8"] == 8
            values.append(f'{r["parents5_mean_rel_l2"]:.3f} / {r["parents5_mean_iou"]:.3f} / {100*r["parents5_mean_holdout_clean"]:.1f}')
        lines.append(" & ".join([name, *values]) + r" \\")
    (BASE / "manuscript" / "table_strong_nonlinear.tex").write_text(CONTENT.replace("@VALUES@", "\n".join(lines)).lstrip())
    write_matched_table()
    write_load_range_table()
