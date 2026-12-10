# 逐件数据与复现

六个独立合成母体的完整复现包包含原窗口复波、原开关状态、归档 70 dB 重建、相位重放终点、两个物理留出、切线矩阵和右奇异向量。可把压缩包解到一个新目录，保留里面的 `research/` 和 `.artifacts/` 层级。原根目录上复现时，输出只落在本轮目录。 [源码和数组下载](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-sensitivity-nullspace-20261210)

## 谁是六件母体

父轮为 Inv_SLAM 的 `pmpc09_3d` 公开合成集，连续物体的 6³ 真材数组在两夹具间逐元素一致。这批母体在开工前已参加父轮开发、反演比较和 V6.1 报告。频率、几何、噪声及相位变化沿同一个物体配对。 [父轮报告](../port_maxwell_highq_parasitic_20261209/index.html)

|母体完整 ID|目标|
|---|---|
|pmpc09_3d_01|斜置椭球|
|pmpc09_3d_02|偏心不等双球|
|pmpc09_3d_03|偏心壳|
|pmpc09_3d_04|交叉条|
|pmpc09_3d_05|渐变胶囊|
|pmpc09_3d_06|三叶体|

A 的原始仪表波 ID 含基板、原 SNR、负载和种子，记录在相位逐件表和 `phase_sweep/freeze.json`。每个相位端点是在同一个原波 ID 上改变表征后的反演。B 的 `fit_id`、`fit_path` 记录老重建归属，`raw_array_path` 指向新计算的锚点切线。背景和真值两次分析读取同一终点。用于画图的前向先验与拟合阶段没有新增训练。

## 从包内数组再现图表

从解压根执行。正式运行环境为 Apple M4、Python 3.13.13。A 用六个进程，各进程 BLAS 一线程。B 用单进程 BLAS 一线程。复跑拟合的墙钟取决于机器，恢复结果时读取包内实跑的时间和停止回执。

```sh
study=research/port_maxwell_sensitivity_and_nullspace_20261210
python3 -m pip install -r "$study/requirements.txt"
python3 -B "$study/phase_sweep.py" score --workers 6
python3 -B "$study/wave_sensitivity.py"
python3 -B "$study/refine_phase_boundaries.py" --workers 6
python3 -B "$study/jacobian_nullspace.py"
python3 -B "$study/astra_rank_certificate.py"
python3 -B "$study/astra_phase_replay.py"
python3 -B "$study/verify_delivery.py"
python3 -B "$study/figures.py"
python3 -B "$study/render_site.py"
```

`phase_sweep.py score` 由已存的六件端点重算两组留出，`refine_phase_boundaries.py` 若发现已存端点，直接验证并评分。复跑 A 的拟合时，将新目录传给 `--out`、新表目录传给 `--evidence`，依次执行 `prepare`、`fit`、`score`，并把相同目录传给 `refine_phase_boundaries.py`。B 的输入是已经归档的父窗口重建，从新前向重算切线，无需另做反演。开发件离散地板、5+1 的空场锚、25/50 Ω 等标定标准都沿用原波级联。

## 对照表与数组

|入口|内容|
|---|---|
|[相位主表](evidence/phase_q_sensitivity.csv)|84 格的六件中位和四分位，含 Rel-L2／IoU、内部／背景、原波、H1/H2、时间和停止统计|
|[相位逐端点](evidence/phase_q_sensitivity_objects.csv)|504 行，绝对复 RMS、按各自参考噪声换算的值、端点路径与观测完整 ID|
|[红线实测表](evidence/phase_redlines_measured.csv) · [穿越实测表](evidence/phase_boundaries_measured.csv)|门槛从零起的合格前缀、最大合格测点、交叉或门槛的细化实测括区|
|[细化端点](evidence/phase_refined_endpoints.csv) · [配对敏感度](evidence/phase_q_sensitivity_pairs.csv)|括区的实际追加拟合和双留出，以及同物体对比|
|[归档对照](evidence/phase_q_sensitivity_references.csv) · [±2° 重放差](evidence/phase_q_sensitivity_archive_replay.csv)|旧馈路、原理想校准、准确开关和原配置的逐件重放|
|[相位的波导数](evidence/phase_wave_sensitivity.csv) · [放大倍率](evidence/phase_wave_sensitivity_summary.csv)|同一真材料处的原波导数、增量和设备总错配|
|[Jacobian 逐件分解](evidence/jacobian_nullspace_decomp.csv) · [总表](evidence/jacobian_nullspace_summary.csv)|72 行，包括两种数值秩、热噪有效秩、结构核、能量分解和原文件名|
|[独立证书](evidence/astra_dyadic_minors.json) · [投影复查](evidence/astra_factor_projection.csv)|实际矩阵的满秩子式、右向量正交性和投影闭合|

A 的每个 `fits/<window>/*.npz` 包含 `x`、`S`（端口全阵预测）、`prediction`（活动仪器原波）和 `receipt`。同名 `holdout_predictions/<window>/*.npz` 包含 `H1`、`H2`、细网真值仪表波和旧馈路对照。相位和幅值上限由端点回执标识。原波输入由 `packets/<window>/fit.npz` 保存，独立评分真值随父 `sealed.npz`。物理数字采集可访问真实器件负载以合成和缩放表征。反演只使用生成的表征端接，Oracle 同时知道真实上游馈路。

B 的每个 `jacobian_nullspace/*.npz` 包含 `J_real`、`S12`、`singular_values_raw`、`right_singular_vectors`、`dimension_cutoffs` 和各分量实空间数组。右奇异向量的列索引依次是可检、弱、核，`dimension_cutoffs` 给出两个分界和总长 216。20 码还含实加载因子，精确核按组合的物理因子确定。单频切线的 \(0.10\sqrt{216}\) 噪声尺度与相位扫描的原波残差口径各自独立。

## 面向实测的续接点

先复测 3.00 GHz 同参考面的空场标准和独立复波，分开记录上游标定漂移及逐物理开关档的幅相误差和相关性。实物用相同驻留时间定义复噪声 RMS，另记闭腔的负载与测得线宽。待取得实际设备原波和已知材料的留出后，再验证这里的相位公差能否迁移。 [结果与适用条件](REPORT_ZH.md)
