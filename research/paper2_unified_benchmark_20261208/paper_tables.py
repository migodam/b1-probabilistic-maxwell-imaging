"""Render LaTeX main tables and readable web tables from the scored ledgers."""

from argparse import ArgumentParser
import csv
from html import escape
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = {"trace_dual":"Adaptive double-wall trace", "trace_conformal":"Conformal trace",
          "born_continuous":"Continuous first Born", "born24_210s":"Voxel first Born",
          "dbim_tv24_210s":"DBIM--TV, 210 s", "dbim_tv24_720s":"DBIM--TV, 720 s",
          "cie24_210s":"3D FFT--CIE-I"}
SOLVER_CASES = (
    ("double",24,5.,0.,1.5),
    ("shell",32,8.,.05,1.5),
    ("double",32,8.,0.,1.5),
    ("shell",32,8.,.05,2.5),
)
SOLVERS = (
    ("Diagonal BiCGSTAB", "jacobi_bicgstab", ("operator_full_fp64",)),
    ("Diagonal GMRES", "jacobi", ("operator_full_fp64",)),
    ("Unshifted GMRES, paired", "no_shift", ("scalar_shift_t4",)),
    ("Real scalar shift GMRES", "real_only", ("scalar_shift_t4",)),
    ("Negative imaginary shift GMRES", "negative_imag", ("scalar_shift_t4",)),
    ("Vector CBS, common equation", "vector_cbs", ("operator_full_fp64",)),
    ("Fixed-material CIE", "cie_state", ("operator_full_fp64",)),
    ("Original passive Fourier--Local, block recycling", "passive_recycle", ("operator_full_fp64",)),
    ("Matched original Fourier--Local, independent", "gershgorin_historical_independent",
     ("support_shell_t4","support_large_t4")),
    ("Support-adapted Fourier--Local, independent", "support_psd_inverse_mean_independent",
     ("support_shell_t4","support_large_t4")),
    ("Matched original Fourier--Local, block recycling", "gershgorin_historical_keep6",
     ("support_shell_t4","support_lossless_double_t4","support_large_t4")),
    ("Support-adapted Fourier--Local, block recycling", "support_psd_inverse_mean_keep6",
     ("support_shell_t4","support_lossless_double_t4","support_large_t4")),
)


def text(value):
    return "—" if value is None or value == "" else str(value)


def real(value,digits=2,multiplier=1.):
    return "—" if value is None or value == "" else f"{multiplier*float(value):.{digits}f}"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def tex_string(value):
    cleaned = text(value).replace("—","---").replace("–","--").replace("³",r"$^3$")
    cleaned = cleaned.replace("%",r"\%").replace("&",r"\&").replace("_",r"\_")
    return cleaned


def write_table(out, tag, title, headers, rows, note=None, text_columns=2):
    head = " & ".join(tex_string(f) for f in headers)+r" \\"
    data = [" & ".join(tex_string(f) for f in row)+r" \\" for row in rows]
    tail = (r"\par\smallskip\footnotesize "+tex_string(note)+"\n") if note else ""
    strings = [r"\begin{table*}[t]",r"\centering",r"\caption{"+tex_string(title)+"}",
               r"\label{tab:"+tag+"}",r"\setlength{\tabcolsep}{3.4pt}",r"\small",
               r"\resizebox{\linewidth}{!}{%",
               r"\begin{tabular}{"+"l"*text_columns+"r"*(len(headers)-text_columns)+"}",
               r"\toprule",head,r"\midrule",*data,r"\bottomrule",r"\end{tabular}}",tail+r"\end{table*}"]
    (out/(tag+".tex")).write_text("\n".join(strings)+"\n")
    body = ["<section>","<h2>"+escape(title)+"</h2>","<div class='scroll'><table><thead><tr>"+
            "".join("<th>"+escape(t)+"</th>" for t in headers)+"</tr></thead><tbody>"]
    body += ["<tr>"+"".join("<td>"+escape(text(v))+"</td>" for v in row)+"</tr>" for row in rows]
    body.append("</tbody></table></div>")
    if note:
        body.append("<p>"+escape(note)+"</p>")
    body.append("</section>")
    return "\n".join(body)


def table1(out, atlas):
    trials = {}
    relevant_panels = {panel for _,_,panels in SOLVERS for panel in panels}
    for r in atlas:
        if r["panel"] not in relevant_panels or int(r["sources"])!=81:
            continue
        case = r["shape"],int(r["grid"]),float(r["eps_max"]),float(r["tan_delta"]),float(r["D_lambda"])
        key = case,r["panel"],r["arm"]
        if key in trials:
            raise ValueError(f"Duplicate 81-source solver record for {key}")
        trials[key] = r
    rows = []
    for label,arm,panels in SOLVERS:
        row = [label]
        for case in SOLVER_CASES:
            candidates = [trials[case,panel,arm] for panel in panels if (case,panel,arm) in trials]
            if len(candidates)>1:
                raise ValueError(f"Multiple specified panels for {case}/{arm}")
            trial = candidates[0] if candidates else None
            if trial:
                row.extend((f"{trial['passed']}/81",real(trial["wall_s"])))
            else:
                row.extend((None,None))
        rows.append(row)
    native = [r for r in atlas if r["panel"]=="native_cbs_t4" and r["shape"]=="shell"]
    if len(native)!=1:
        raise ValueError("Expected the separate native MacroMax core--shell audit")
    n = native[0]
    return write_table(out,"table1","Table 1. T4 state solves at four material and electrical-size conditions",
                       ("Solver", "A passed", "A (s)", "B passed", "B (s)", "C passed", "C (s)",
                        "D passed", "D (s)"),rows,
                       "A: lossless pair, 24³, peak permittivity 5, diameter 1.5 wavelengths. "
                       "B: lossy core--shell, 32³, peak 8, loss tangent 0.05, diameter 1.5 wavelengths. "
                       "C: lossless pair, 32³, peak 8, diameter 1.5 wavelengths. D: same settings as B with diameter 2.5 wavelengths. "
                       "Passes use the original relative residual 1e-5. Times include the achieved passes at stopping. "
                       f"Native MacroMax in B qualified {n['passed']}/{n['sources']} on its own equation in {real(n['wall_s'])} s, "
                       f"with common-equation residuals {real(n['common_vie_min'],3)}--{real(n['common_vie_max'],3)}. "
                       "The full CSV contains all 99 original runs and paired controls.",text_columns=1)


def table2(out, data):
    rows = []
    for r in data:
        rows.append((r["case"],r["arm"],real(r.get("fit_rel_l2"),1,100.),real(r.get("cross_only_rel_l2"),1,100.),
                     real(r.get("in_pp_rel_l2"),1,100.),real(r.get("in_tp_rel_l2"),1,100.),
                     real(r.get("out_pp_rel_l2"),1,100.),real(r.get("out_tp_rel_l2"),1,100.),
                     real(r.get("iou"),3),real(r.get("total_seconds"),1)))
    return write_table(out,"table2","Table 2. Fresnel 3D geometry and unseen complex waves",
                       ("Object and pose","Method","Fit co-pol. %","In-fit bands cross-pol. %","5.25 co-pol. %","5.25 cross-pol. %",
                        "New co-pol. %","New cross-pol. %","Volume IoU","Total time (s)"),rows,
                       "Co-polarized and cross-polarized refer to the transmit and receive polarizations. "
                       "The figures are relative complex-wave errors. Volume IoU is intersection divided by union. "
                       "The electronic table provides absolute RMS, timing, convergence and calibration provenance.")


def table3(out, summary):
    rows = []
    for r in summary:
        n = r["planned_or_attempted"]-r["excluded_reference"]
        rows.append(("New blind" if r["cohort"]=="fresh" else "Historical replay",LABELS[r["arm"]],
                     f"{r['both_1253']}/{n}",f"{r['both_3']}/{n}",real(r["median_hold_port_sigma"]),
                     real(r["median_hold_freq_sigma"]),real(r["median_material_rel"],3),
                     real(r["median_strong_material_IoU"],3),real(r["median_total_seconds"],1)))
    return write_table(out,"table3","Table 3. Blind shell and stress specimens on identical 32-transmit input",
                       ("Cohort","Method","Both at 1.253×","Both at 3×","Angle error / noise","Frequency error / noise",
                        "Material rel. error","Volume IoU","Median time (s)"),rows,
                       "Both tests refers to separate unseen-angle and unseen-frequency waves. Error and noise use root-mean-square amplitude. "
                       "The zero-bias two-block benchmark is 90.23 percent. "
                       "Median computation uses scored rows. Pass counts retain the predeclared qualified cohort denominator.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--atlas",type=Path,default=HERE/"atlas/table1_all_arms.csv")
    parser.add_argument("--fresnel",type=Path,default=HERE/"fresnel_results/table2_fresnel.csv")
    parser.add_argument("--shell",type=Path,default=HERE/"shell/results.json")
    parser.add_argument("--out",type=Path,default=HERE/"tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    blocks = (table1(args.out,read_csv(args.atlas)),table2(args.out,read_csv(args.fresnel)),
              table3(args.out,json.loads(args.shell.read_text())["summary"]))
    html = "<html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>" \
           "<title>Paper 2 benchmark tables</title><link rel='stylesheet' href='../report.css'><body>" \
           "<main><h1>Three-dimensional Maxwell benchmark</h1>\n" + "\n".join(blocks) + "</main></body></html>\n"
    (args.out/"index.html").write_text(html)


if __name__ == "__main__":
    main()
