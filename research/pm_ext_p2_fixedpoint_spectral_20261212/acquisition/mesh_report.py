"""Refresh the acquisition section from the archived diagnostics, after all solves."""
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))
table=read("grid_effect.csv")
details=read("frequency_audit.csv")
measurements=read("observations.csv")
assert (len(table),len(details),len(measurements))==(8,80,48)
by_name={r["name"]:r for r in table}
names={"four_cubes":"四立方体", "eccentric_core_shell":"偏心核壳",
       "hollow_cube":"空心立方体", "two_cubes":"双立方体",
       "crossed_bars":"交叉棒", "graded_shell":"渐变壳",
       "eccentric_core_shell_high":"高对比偏心核壳", "hollow_cube_high":"高对比空心立方体"}
def pct(x):
    return f"{float(x)*100:.2f}%"
rows=[]
for name,label in names.items():
    r=by_name[name]
    def pair(k): return pct(r[k+"_raw_rel"])+" / "+pct(r[k+"_contrast_rel"])
    rows.append(f'| {label} | {pct(r["coarse12_material_rel"])} | {pair("coded")} | {pair("h1")} | {pair("h2")} | {float(r["h2_rms_noise_units"]):.2f} |')
new=[r for r in details if r["name"].endswith("_high")]
assert len(new)==20
def h2(key): return pct(by_name[key]["h2_contrast_rel"])
intro=f"""## 高对比下的细网差异

24³ 与 32³ 各保留全部八件的五频原波。新增 20 个频点系统的最大原方程相对残差为 {max(float(r["true_VIE_rel_max"]) for r in new):.3g}。对比度升高后，4.6 GHz 的扣空场网格差在偏心核壳上从 {h2("eccentric_core_shell")} 变为 {h2("eccentric_core_shell_high")}，在空心立方体上从 {h2("hollow_cube")} 变为 {h2("hollow_cube_high")}。同一细格内可以配对比较方法，但两格间的差异限制了对连续介质成像精度的解释。

每个复波单元依次给出清洁总波差与扣空场后的散射波差，两者均用 32³ 结果归一。材料列比较两套细格投到 12³ 后的连续对比度，最后一列为 H2 复波网格差的均方根除以热噪声均方根。

| 材料 | 材料差 | 训练总波 / 散射波 | H1 总波 / 散射波 | H2 总波 / 散射波 | H2 噪声倍数 |
|---|---|---|---|---|---|
"""+"\n".join(rows)+"""

![两套独立细网的波形敏感性](grid_effect.png)

[图件 PDF](grid_effect.pdf) · [逐材料数据](grid_effect.csv) · [支撑与总耗时](grid_summary.csv) · [分频复数波形差](grid_frequency.csv)
"""
p=HERE/"README.md"
text=p.read_text()
a=text.find("## 高对比下的细网差异")
b=text.index("## 改变了什么")
p.write_text(text[:a if a>=0 else b]+intro+"\n"+text[b:])
