# 如何复核每次决策、反演与留出波

[结论](REPORT_ZH.md) · [三维逐件比较](viewer.html) · [延迟计算器](phase.html) · [复算和数据包](HANDOFF_ZH.md)

## 从一个样本查到一组对照

以 `p7v2o_sparse_05_s70_k12_serial_native` 为例。它是开域第 5 件稀疏双异常、70 dB、12 码、总计 24 秒、以原生控制器实时计费的串行扫描。用这个完整的 `observation_id` 联结开域表。在主附件 `.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212` 下读取 `native/legal/sparse_05_s70_k12_serial.npz`。同名预测在 `native/pred`，独立复核在 `native/audit`。评分标签在 `sparse_open/vault/sparse_05.npz`，在线和终局求解都不能读取。

- `panel` 为 `classic` 或 `sparse`。各自恰有六个材料，频率、SNR、预算和重复实现不能增加样本数。条件集等权，同时列两档。旧六件以母研究 `pm_highres3d_20261211` 相同档位作源。新六件的几何、正演和共用热噪方向见[来源 ID](fields/open_sources.csv)。
- 开域主组 576 行。随机为 `random`，空场材料 D 为 `empty`，裸网 Fisher D 为 `network`。串行 `serial` 先买四码，流水 `pipe` 先买八码。24 码额外有母本归档 `archive`、取消覆盖的单点 `sharp`、镜像有保护 `biased`、镜像无保护 `hard`。8 码流水与空场 D 的输入完全相同，首次算出的解可供另一个标签引用。
- 原生复算 192 行。`serial_native` 从收到复波到生成字节命令逐轮重计费，实际波形改变后独立求解。`pipe_native` 每次均在截止点前完成，输入与普通流水相同，指向主组同名去后缀预测。`wire` 是在 1,820 种接线中先选裸网 A 最小的一种，`uniform` 把每轮空间权重冻结为全域均匀。二者各 24 行，仅用于机制比较。总计 816 个会话，696 组实际独立训练输入。
- 高 Q 闭腔独立 10 件。首组 540 行，扩大候选和优化重放 100 行，删反馈和粒子组 100 行。其 `async` 为流水，`fi` 为裸网 D。对于额外附表，和 `panel` 或者子目录一起检索原始行号。PEC 主、扩池、快速、粒子各自存储，请勿按名称直接拼表。

## 每一列的单位

|关注点|定义与局限|
|---|---|
|材料|`rel_l2` 是反演网格材料相对独立细网投影的连续 L2。`fine_rel_l2` 把每个逆体素常值复制到细格计算。开域 `inside_rel_l2_30` 为 χ≥.30 的真阳区域相对误差，`bg_rms_30` 为其余区域的预测 RMS。`target_interior_rel_l2` 和 `background_rms` 保留母本内外区定义。|
|结构|`iou_30` 用估计与参考各自 ≥.30 的区域求交并比。`volume_ratio_30` 为估计体积除以真体积。`fpr` 以全部背景为分母，`fdp` 以预测阳性为分母，`tpr` 以真实阳性为分母。开域主结构在 24³ 细格，PEC 主结构在 6³ 粗格，另列细格。|
|核心与定位|开域稀疏 `core_ratio` 为各分量中心区均值与真实平台对比度之比的平均。`centroid_error` 是正对比度质量质心偏差。`peak_error` 为全局峰到最近连续中心的距离。单位均为 3 GHz 波长。经典组峰误差参照真峰值 90% 以上区域。闭腔定位单位为 6³ 网格步长。|
|检出|开域在 26 邻域找 ≥.30 的局部峰，用半径 .15 波长的一对一匹配。闭腔半径是 1.5 个粗格。`missed` 为未匹配的真分量数，`unassigned_peaks` 为开域未匹配峰数。只有匹配项才有 `matched_error`。完整漏检和误报必须同时看。|
|端口|主列为 `h1_noisy_contrast_relative`、`h2_noisy_contrast_relative`，即预测减实收的复范数除以实收减空场的复范数。`*_clean_*` 改用无噪参考。`*_rms` 为单复数 RMS，`*_relative` 中去掉 `contrast` 时直接除以原波范数。`*_over_sigma` 为 RMS 除以复噪声 RMS。H2 调制误差还去除逐通道码间均值。|
|时长|无后缀换算的 `_s` 为秒，`_ms` 为毫秒。`wall_ms` 是从前缀可读至输出完整控制字的墙钟，`stall_s` 是未被在途批次遮蔽的决策时间，`dwell_per_source_s` 是一频一源的积分。实际超时保留。|
|终止|`converged` 同时要求无阻尼局部模型的下降、步长、投影 KKT、原方程残差和独立审计。`nfev` 包括低频热身和阶段入口，`four_trials` 只数四频试步。早期步数列为同一 GN 轨迹上限，不能与旧求解器直接等同。|

## 开域的测量与计时

|输入或记录|内容|
|---|---|
|[扫描账本](evidence/acquisitions.csv) · [逐时隙](evidence/codebooks.csv) · [核对摘要](evidence/acquisition_audit.json)|固定接线、每次采集、码序、标准差和预算闭合。接线 A 另有[扫码记录](wiring/observations.csv)。|
|[逐次决策](evidence/decisions.csv) · [分位数](evidence/timing.csv) · [各档总时间](evidence/time_totals.csv)|包含镜像压力的首次计费及原生复采。空场设计时钟保存在附件 `static.json`、`uniform.json` 与[接线设计](wiring/design.json)。|
|[原生逐轮](evidence/native_rounds.csv) · [训练波比较](evidence/native_sessions.csv) · [三遍负载重放](evidence/native_load.csv) · [真实主机节拍](evidence/host_clock.csv)|最后两项单独记录计算和调度，未替换首轮扣时。|
|[接线选择](wiring/README_ZH.md) · [无反馈](FEEDBACK_ZH.md) · [数值续算](REFINE_ZH.md)|均为补充方案，不改变初始假设。|

## 全波终局和配对检验

|表格|用途|
|---|---|
|[逐条原始评分](evidence/scores.csv) · [全臂中位数](evidence/medians.csv) · [稀疏分量](evidence/component_hits.csv) · [定位汇总](evidence/sparse_summary.csv)|完整带噪和无噪 H1、H2，核心、位置、支撑和体积。每条开域 H1 有 768 个复数，H2 有 240 个。`both` 的分量计数是两次配对观察。|
|[初算分数](evidence/initial_scores.csv) · [首次修正上限](evidence/first_precision_scores.csv) · [后续段](CONTINUATION_ZH.md) · [变动](evidence/corrections.csv) · [高精度轨迹](evidence/refinements.csv) · [接线终点](wiring/endpoints.csv)|首次证书未过的结果与统一校正后的结果并列。接线组另存完整[轨迹](wiring/trajectory.csv)。|
|[逐项证书](evidence/solver_receipts.csv) · [独立计算成本](evidence/cost_totals.csv)|按 `shared_input` 去重。初算硬件分组，校正 CPU 时间包含在求解总额中。旧复核和新复核分列。并行任务的各自墙钟相加不等于项目经过时长。|
|[逐条件对比](evidence/individual.csv) · [逐物体](evidence/objects.csv) · [组比较](evidence/paired.csv) · [实际删一件重算](evidence/delete_one.csv)|误差比为方案除以参考。差值为方案减参考。先对同件两档求均值，对数比再跨物件取均值并取指数。`p_lower` 为对物件对数比差枚举正负符号的单侧概率。|
|[5% 联合判据逐项](evidence/gate_detail.csv) · [各档与两档合取](evidence/gate_counts.csv) · [曲线数据](evidence/curve_data.csv)|误差三个门、IoU 及收敛缺一不可。对照同物件的空场 24 码。`pass0` 不容许 IoU 损失，`pass5` 与 `pass10` 均容许 .02，`raw` 列忽略证书。|
|[粗定位全轨迹](evidence/localizer.csv) · [镜像试验](evidence/mislocalization.csv)|所在块、真支撑上的权重、方差和实际位移。误定位的严重程度由位置变动和终局退化共同判读。|
|[S03 初值与局部解](BASINS_ZH.md) · [同训练波可行点](evidence/feasible_points.csv) · [四条补充试验](evidence/restart.csv)|主表固定后额外使用另一接线测量作为初值。原目标、材料、预测与计费分列。|
|[母本双阶段评分](evidence/historical.csv) · [跨版本差异](evidence/historical_pairs.csv)|读取原保存的 36 个 full 终点，复核原表后再算。历史终止规则不同，仅作背景。|

## 信息的来源

[逐件场、精度和上界](FIELD_ZH.md)集中说明 544 池与 531,441 全三态、24³ 目标与 12³ 投影的区别。以下表使用同一 64 维 DCT 局部精度，不能用作在线定位输入。

|表格|含义|
|---|---|
|[逐路径](evidence/truth_information.csv) · [汇总](evidence/information_summary.csv) · [计算费用](evidence/information_cost.json)|`nominal` 使用标称器件，`as_built` 使用真实合成误差。`net_delta` 是实际驻留下相对空场 D 的信息差，`path_delta` 给同一路径全额驻留，`time_loss` 为两者之差。|
|[临界时间](evidence/latency_margins.csv) · [交互行](evidence/phase_cases.csv) · [特征值](evidence/phase_eigenvalues.npz)|`end_to_end_threshold_ms` 含流水窗口，零表示即使免费也没有正增益。`hidden_*_delta` 已按真实窗口换算。流水的 `threshold_ms` 与 `at*_delta` 是仅看超出在途窗口的部分。|
|[跨物件换码](evidence/transferred_codes.csv) · [去掉位置反馈](fields/feedback.csv)|固定噪声档，比较同一物体在自身和同组其余物体码序下的免费信息。五种调换是诊断，不能当作五件额外样本。|
|[高 Q 独立重算](evidence/pec_crosscheck.csv) · [配对](evidence/pec_crosscheck_pairs.csv) · [最大偏差](evidence/pec_audit.json)|从三维材料、全部预测和测量数组重算高 Q 主指标及预算，未用原评分函数。|
|[PEC 主试验](cavity/REPORT_ZH.md) · [删反馈及粒子](cavity/ensemble/REPORT_ZH.md) · [全部可用码](cavity/expanded/REPORT_ZH.md)|各自的预算、器件、网格和 KKT 数值处理在分项报告内。|
|[Walsh 网络结果](router/summary.csv) · [解析下界](router/certificate.json) · [逐实现](router/realizations.npz)|一个可控制模式的解析网络。15 个扇区是同一台装置的未知位置，不能并入三维独立材料数。|

## 固定色标的三切面与体积

[交互全臂](viewer.html)与[切面坐标](evidence/cuts.csv)。以下图板按目标几何固定切面，列出两档条件，避免只挑最好的一档。

|物体|70 dB|80 dB|
|---|---|---|
|four_cubes|[图板](figures/materials/four_cubes_70.png)|[图板](figures/materials/four_cubes_80.png)|
|eccentric_core_shell|[图板](figures/materials/eccentric_core_shell_70.png)|[图板](figures/materials/eccentric_core_shell_80.png)|
|hollow_cube|[图板](figures/materials/hollow_cube_70.png)|[图板](figures/materials/hollow_cube_80.png)|
|two_cubes|[图板](figures/materials/two_cubes_70.png)|[图板](figures/materials/two_cubes_80.png)|
|crossed_bars|[图板](figures/materials/crossed_bars_70.png)|[图板](figures/materials/crossed_bars_80.png)|
|graded_shell|[图板](figures/materials/graded_shell_70.png)|[图板](figures/materials/graded_shell_80.png)|
|sparse_01|[图板](figures/materials/sparse_01_70.png)|[图板](figures/materials/sparse_01_80.png)|
|sparse_02|[图板](figures/materials/sparse_02_70.png)|[图板](figures/materials/sparse_02_80.png)|
|sparse_03|[图板](figures/materials/sparse_03_70.png)|[图板](figures/materials/sparse_03_80.png)|
|sparse_04|[图板](figures/materials/sparse_04_70.png)|[图板](figures/materials/sparse_04_80.png)|
|sparse_05|[图板](figures/materials/sparse_05_70.png)|[图板](figures/materials/sparse_05_80.png)|
|sparse_06|[图板](figures/materials/sparse_06_70.png)|[图板](figures/materials/sparse_06_80.png)|
