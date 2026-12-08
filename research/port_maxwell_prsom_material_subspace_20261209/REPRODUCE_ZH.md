# 复现与交接

[主报告](REPORT_ZH.md) · [判据与切分](PROTOCOL_ZH.md) · [逐件结果与原图](RESULTS_ZH.md) · [原始数组与源码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-prsom-material-subspace-20261209)

解压数据包到一个工作根，保留 `research/` 和 `.artifacts/` 的相对位置。包内含 21 件的父训练波、已知网络和独立评分原始资料、原四后端所需源码、全套新求解器、已封存终点和轨迹、复波、电流数组与逐件图。复算依赖 Python、NumPy、SciPy、Matplotlib、threadpoolctl。网页渲染另需 Markdown 和 latex2mathml。包内旧 TM 评分源码的工作根改为相对位置，数值逻辑沿用原版本。

从工作根运行。标准目录中已有完整结果时，在线入口原样复用已封存的作业。要重计墙钟，给两次拟合及评分同一个新的 `--out` 目录。本轮先在相同单线程环境逐件运行四后端，再运行新方法，组内固定轮转顺序。矢量原评分的可选 Metal 修正按原基准资格启用，原始评分也可纯 CPU 复算。

```sh
study=research/port_maxwell_prsom_material_subspace_20261209
out=.artifacts/port_maxwell_prsom_material_subspace_20261209
python=python3

"$python" -B "$study/campaign.py" --out "$out" --methods dbim tsom fft_tsom shifted
"$python" -B "$study/campaign.py" --out "$out" --methods prsom dual takagi takagi_control prsom_fourier
"$python" -B "$study/audit_dual.py" --out "$out/dual_audit"
"$python" -B "$study/score_campaign.py" --out "$out"
"$python" -B "$study/audit_campaign.py" --out "$out"
"$python" -B "$study/summarize.py" --out "$out"
"$python" -B "$study/figures.py" --out "$out"
uv run --with markdown --with latex2mathml python -B "$study/render_site.py"
```

`observations.csv` 记录 21 个完整冻结构成，TM 包留存两个方向的 12² 原波，矢量包留存 78 个独立复数样本。H1 取未见站点，H2 取独立频率。已保存结果中每个材料的所有臂复用同一份波和方差。在线 `campaign.py` 只打开背景和训练合法包。真材料和 H1/H2 由 `score_campaign.py` 独立打开。

| 同批证据 | 如何读取 |
|---|---|
| `vector_online/*.npz` 和 `tm/online/*/*.npz` | 零起点，按共同原波目标改善的全波候选，终点材料、合法训练观测、预测、方差、入池时间 |
| 同名 JSON | 状态调用、拒步、迟到终止、各方法的实秒数、候选审计与模态释放记录 |
| `current_basis/*_band0.npz` | PR-SOM 的实际基、截断可见基、全接收行基、数据锚及辅助电流。若终点秩更高，另有 `_terminal.npz` |
| `current_scores/*__truth.npz` | 同离散上的真材料、内部体电流及目标支持。候选同名文件保存完整 Maxwell 电流、投影尾和可用的辅助电流 |
| `vector_scores/*.npz` 和 `tm/scores/*/*.npz` | 真值及恢复图、测得和清洁的留出波、各网格预测。3D 保存迹的体积和材料图表可重算的张量参数 |
| `dual_audit/*.npz` | 高分辨率实化 Jacobian、自由集、TV、阻尼、先验梯度、原端口导数和所有对照方向 |
| `paired_results.csv` 和 `delivery_audit.json` | 逐件全部指标、网格资格、波分复算、共同输入与付费审计核对 |

投影用同一真材料在同一反演离散上的精确受载电流做参考。在线有电流子空间的臂给出最优线性投影及实际含噪仿射锚的投影。两者对全域最小二乘投影，再分别量全域和真目标内部。无子空间截断的材料更新臂保存由其材料重解的电流误差。收敛的状态求解残差另列。

同频 Takagi 轴由目标训练原波逆 RF、噪声推送、Takagi 分解及固定 3/6/9/12 顺序决定。TM 按历史标量原波权重执行，完整协方差用于模态轴排序。当前比较的阈值与发射、接收屏蔽规则均在[冻结合同](PROTOCOL_ZH.md)。
