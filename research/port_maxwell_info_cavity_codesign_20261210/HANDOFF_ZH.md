# V7 数据、复算和中断恢复

[研究裁决](REPORT_ZH.md) · [冻结合同](PROTOCOL_ZH.md) · [独立评审](REVIEW_ZH.md) · [复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-info-cavity-codesign-20261210)

研究目录以项目根为参照。既有 V6.1 正向、码本、母体和随机方向按原路径读取。V7 产物写到 `research/port_maxwell_info_cavity_codesign_20261210`；可恢复的原波、拟合检查点、空场分块缓存和终端记录写到 `.artifacts/port_maxwell_info_cavity_codesign_20261210`。独立试件按 `pmpc09_3d_01` 至 `pmpc09_3d_06` 计；完整观测 ID 由 `对象/装置/采集条件` 组成，H1/H2 增加 `/h1`、`/h2` 后缀。旧真值和旧结果的曝光记录见实验合同。

## 可复现入口

使用 Python 3.13 的可用解释器，安装本目录依赖。现成项目工作树含父轮原文件。公开环境可从 V7 复现包起步，包内含冻结代码和所需父轮只读输入，保持解压后的原始层级。从头生成区分训练原波与评分数组的运行合同需要 `research/port_maxwell_parasitic_ceiling_break_20261209/evidence/{legal,sealed}_3d.npz`。从 V6.1 直接复用 12³ 对照的正向矩阵是可选加速，缺少该缓存时脚本使用相同算子重算。 [V6.1 完整继承包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)

```sh
study=research/port_maxwell_info_cavity_codesign_20261210
run=.artifacts/port_maxwell_info_cavity_codesign_20261210
python -m pip install -r "$study/requirements.txt"
python -B "$study/v7_scan.py" --workers 3
python -B "$study/pole_diagnostics.py" --baseline --q-sweep --out "$study/evidence/matched_poles_baseline_and_sweep.json"
python -B "$study/pole_diagnostics.py" --selection "$study/evidence/selected_candidates.json" --out "$study/evidence/matched_poles_candidates.json"
python -B "$study/run_inverse.py" acquire
python -B "$study/run_inverse.py" fit --workers 4
python -B "$study/run_inverse.py" score
python -B "$study/verify_scan.py"
python -B "$study/postfreeze_floor.py"
python -B "$study/phase_control.py" all --workers 3
python -B "$study/summarize_evidence.py"
python -B "$study/figures.py"
python -B "$study/render_site.py"
python -B "$study/pack_reproduction.py"
```

扫描从已有逐几何空场缓存接续。全新扫描可在复现包的空缓存项目副本中运行。成像支持 `--work <独占目录>`，变更选型或数据应写入新运行目录。采集阶段在名义选型冻结后才从物理模型生成目标波。拟合阶段读取各装置的 `legal.npz` 和 `contract.json`。在所有拟合齐备后，评分阶段加载 `sealed.npz` 的真值和双留出波，写出与原数组对应的索引。已完成的数值证据可直接使用 `figures.py` 渲染。

## 证据索引

|文件|用途|
|---|---|
|[scan_freeze.json](evidence/scan_freeze.json) 与 [selected_candidates.json](evidence/selected_candidates.json)|空场选型、编号、几何、20 个档位码、三态复反射及候选冻结规则|
|[pareto_echo_vs_logdet.csv](evidence/pareto_echo_vs_logdet.csv) 与 [pareto_spectra.npz](evidence/pareto_spectra.npz)|首返、全部返程和跨码去均值波幅，两档 SNR 完整谱、Pareto、无源性|
|[phase_load_scan.csv](evidence/phase_load_scan.csv)、[mode_overlap.json](evidence/mode_overlap.json)|被动三态电抗枚举、空腔裸模谱、局部重叠指标|
|[matched_poles_baseline_and_sweep.json](evidence/matched_poles_baseline_and_sweep.json)、[matched_poles_candidates.json](evidence/matched_poles_candidates.json)|同馈电模型的匹配端口复极点延拓、残差和验证|
|[optimal_cavity_3d_scores.csv](evidence/optimal_cavity_3d_scores.csv)|70/80 dB 六件材料分别评分，含初始预算、停因、H1/H2 和体积|
|[phase_robustness_comparison.csv](evidence/phase_robustness_comparison.csv)|75 dB 五档相位应力，含对本装置同目标 0° 的逐件差值|
|[mid_q_phase_control.json](evidence/mid_q_phase_control.json)、[mid_q_phase_control.csv](evidence/mid_q_phase_control.csv)|单独冻结的 Q=80 密集裸模应力对照，使用独立的 phase_control 缓存|
|[reconstruction_maps.npz](evidence/reconstruction_maps.npz)、[inverse_execution.json](evidence/inverse_execution.json)|完整三维材料端点、留出预测与基准数据、采集和求解收据|
|[observations.csv](evidence/observations.csv)、[paired_main_advantage.csv](evidence/paired_main_advantage.csv)|逐观测完整路径及六件材料的配对胜负与逐件删除敏感度|
|[postfreeze_grid_floor.csv](evidence/postfreeze_grid_floor.csv)、[equal_trace_spectra.csv](evidence/equal_trace_spectra.csv)|在选型后复核网格误差与谱形状，使用独立开发件及空腔数组|

三维数组 `x[design,condition,object,x,y,z]` 对应 `design_ids`、`(snr_db,phase_deg)`、`objects` 和 `axes`。同一顺序保存 H1/H2 的预测、干净参考、带噪波和空场。原始场及完整拟合状态见复现包或本地新轮缓存。绘图按六件材料保持配对关系。
