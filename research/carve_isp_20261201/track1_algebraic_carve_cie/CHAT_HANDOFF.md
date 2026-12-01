# Carve Track 1 研究交接

先看[主报告](REPORT_TRACK1_ZH.md)、[理论](THEORY_ALGEBRA_CARVE_ZH.md)与[复现](REPRODUCE_ZH.md)。冻结问法、输入边界与主矩阵见[合同](FREEZE_ZH.md)和[完整观测 ID](ROSTER.json)。接口源文件为 `solver.py`、`carve_physics.py` 和 `baseline_adapter.py`。正式预测来自 `runs/confirmation/code/` 快照。程序与原数组可由发布归档恢复。

R0 在已知参考上直接计算真实畸变传播。R1 处理拒胚后延迟准入和有条件复数自项。R2 改用精确总电流差，从原自由空间 FFT 计算完整的无损本构残差。补充试验分别检验刷新、D-NIE 原权重、与 Soft-CIE 逐一样本的总电流空间。所有分支都沿用独立原频资格。 [公式轮次](THEORY_ROUNDS_ZH.md) · [刷新合同](FREEZE_REFRESH_ZH.md) · [总电流空间](FREEZE_ALIGNMENT_ZH.md)

2018 D-NIE 和 2023 MS-DCIE 直接覆盖已知非均匀宿主下的差分非线性、多尺度和自由空间 Green。本轮贡献的讨论限定在虚拟参考的公开证据、精确带符号盒的界及其有预算的实测。保留足以否证的样本与预算核算。 [文献](literature/PRIMARY_SOURCES.md)

从 `scores/confirmation/SCORES.csv` 取主评分。从 `analysis/confirmation/PAIR_STATISTICS.csv` 取独立单位区间，从 `analysis/confirmation/COST.json` 取预算矩阵。次要刷新、严格总电流和校正各有自己的配对表。对象单位、实际先验、资格和范围写在[来源与合同](PROVENANCE_ZH.md)及[核验](VERIFICATION_ZH.md)。Fresnel 两级独立复场条件均经互易核验。对测量数据的原始授权，使用同一五个作者原件下载入口。

截至结题，正式主矩阵 824、严格空间补充 103、刷新补充 72 和共同校正 72 个臂次已生成。当前成像机制的科研裁决为 NO-GO。理论界与精确离散引擎保持独立价值。最有区分力的反例是原双环的椭圆石胚拟合下降并形成虚假高对比外圈。最大的新机会信号仅来自实际付费候选的早登记离线重放，尚无其后续材料轨迹。 [证据归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/carve-track1-algebraic-cie-20261201)
