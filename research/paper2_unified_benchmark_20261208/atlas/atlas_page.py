"""Render a material-by-material atlas with the two solver metrics kept apart."""

import json


LABELS = {
    "plain":"Unpreconditioned GMRES", "jacobi":"Jacobi GMRES",
    "jacobi_bicgstab":"Jacobi BiCGSTAB", "block":"Block GMRES",
    "recycle":"Recycled block GMRES", "jacobi_recycle":"Jacobi with recycling",
    "fourier":"Fourier–Local GMRES", "fourier_recycle":"Fourier–Local with recycling",
    "passive_recycle":"Passive Fourier–Local with recycling", "vector_cbs":"Vector CBS (common equation)",
    "cie_state":"Fixed-material CIE", "no_shift":"Unshifted GMRES",
    "real_only":"Real-shift GMRES", "negative_imag":"Negative-imaginary-shift GMRES",
}


def method(arm):
    if arm in LABELS:
        return LABELS[arm]
    proxy,_,suffix = arm.partition("_inverse_mean_")
    if proxy == "support_psd" and suffix:
        tail = {"independent":"independent GMRES", "keep0":"block GMRES", "keep6":"recycled block GMRES"}[suffix]
        return "Support-adapted with inverse mean · "+tail
    name = arm.replace("gershgorin","Fourier–Local").replace("support_psd","Support-adapted")
    name = name.replace("historical","original reference").replace("inverse_mean","inverse contrast mean")
    name = name.replace("independent","independent GMRES").replace("keep6","recycled block GMRES").replace("keep0","block GMRES")
    return name.replace("_"," · ")


def render(rows,out):
    panels = ("operator_full_fp64","support_shell_t4","support_lossless_double_t4","scalar_shift_t4","support_large_t4")
    groups = {}
    for row in rows:
        if row["panel"] not in panels or row["sources"]!=81:
            continue
        case = tuple(row[key] for key in ("shape","eps_max","tan_delta","D_lambda","grid"))
        groups.setdefault(case,[]).append({"name":method(row["arm"]),"count":row["passed"],"seconds":row["wall_s"],
                                            "source":"Primary panel" if row["panel"]=="operator_full_fp64" else "Matched control"})
    cases = []
    for case,records in sorted(groups.items(),key=lambda x:(x[0][1],x[0][2],x[0][3],x[0][4])):
        body,eps,loss,size,n = case
        title = ("Pair" if body=="double" else "Core–shell")+f", peak permittivity {eps:g}, "
        title += "lossless" if loss==0 else f"loss tangent {loss:g}"
        title += f", D/λ₀ = {size:g}, {n}³"
        cases.append({"label":title,"rows":records})
    native = [r for r in rows if r["panel"]=="native_cbs_t4"]
    native_rows = ''.join(f'<tr><td>{v["grid"]}³</td><td>{v["passed"]} / {v["sources"]}</td>'
                          f'<td>{v["wall_s"]:.2f} s</td><td>{v["common_vie_min"]*100:.1f}–{v["common_vie_max"]*100:.1f}%</td></tr>'
                          for v in native)
    page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>3D Maxwell state solves</title>
<link rel="stylesheet" href="../report.css">
<style>
label {display:block;font-weight:600;margin-bottom:.3rem} select {max-width:100%;padding:.5rem;font:inherit}
meter {width:100px;accent-color:#087d70} tbody td:nth-child(2) {white-space:nowrap}
.subtle {color:#576974;font-size:.91em}
</style><main><h1>3D Maxwell state solves</h1>
<p>An illumination qualifies at an original-state relative residual of 10⁻⁵ or less. Each run uses 81 incident fields. Wall time and number qualified are recorded separately.</p>
<label for="case">Material and grid</label><select id="case"></select>
<p class="subtle" id="summary" aria-live="polite"></p>
<div class="scroll"><table><thead><tr><th>Method</th><th>Qualified illuminations</th>
<th>Complete time</th><th>Time at incomplete stop</th><th>Evidence</th></tr></thead><tbody id="results"></tbody></table></div>
<h2>Native MacroMax vector CBS</h2>
<p>The 16-illumination runs use the native spectral operator and absorbing boundaries. The last column gives the residual range when their fields are evaluated on the common volume equation.</p>
<div class="scroll"><table><thead><tr><th>Grid</th><th>Native passes</th><th>Wall time</th><th>Common residual</th></tr></thead>
<tbody>__NATIVE__</tbody></table></div>
<p><a href="table1_all_arms.csv">Full data</a> · <a href="figure1_solver_atlas.pdf">Fig. 1 PDF</a> · <a href="../index.html">Report</a></p>
</main><script type="application/json" id="data">__DATA__</script><script>
const tests = JSON.parse(document.getElementById('data').textContent);
const select = document.getElementById('case');
tests.forEach((test, i) => select.add(new Option(test.label, i)));
const render = () => {
  const test = tests[Number(select.value)];
  const outcome = document.getElementById('results');
  outcome.replaceChildren();
  const rows = [...test.rows].sort((a,b) => b.count-a.count || a.seconds-b.seconds);
  const complete = rows.filter(row => row.count === 81);
  document.getElementById('summary').textContent = complete.length ?
    `${complete.length} runs qualified on all 81 illuminations. The fastest took ${complete[0].seconds.toFixed(2)} s.` :
    'Every run in this condition reached its stopping rule before qualifying all 81 illuminations.';
  rows.forEach(row => {
    const tr = document.createElement('tr');
    const values = [row.name, `${row.count} of 81`, row.count === 81 ? `${row.seconds.toFixed(2)} s` : '—',
      row.count === 81 ? '—' : `${row.seconds.toFixed(2)} s`, row.source];
    values.forEach((value, i) => {
      const td = document.createElement('td');
      if (i === 1) {
        const bar = document.createElement('meter'); bar.min = 0; bar.max = 81; bar.value = row.count;
        bar.setAttribute('aria-label', 'Qualified illuminations'); td.append(bar, ' ');
      }
      td.append(value); tr.append(td);
    });
    outcome.append(tr);
  });
};
select.addEventListener('change', render); render();
</script></html>
"""
    data = json.dumps(cases,ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    (out/"index.html").write_text(page.replace("__DATA__",data).replace("__NATIVE__",native_rows))
