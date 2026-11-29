# Track 2 研究交接

原任务是 2026-11-29 的 Codex Parallel Track 2（D+F）。[中文报告](REPORT_ZH.md)给出结论，[冻结合同](FROZEN_ZH.md)和[补充合同](FROZEN_ADDENDUM_ZH.md)定义门槛与预算。原始交付包位于工作区 `.artifacts/hc_cie_20261129/input/HC_CIE_reproducible_bundle_20261129.zip`。查 2.3 的 1,500 步漂移、3.1 的固定材料传播子、4.1 的软可见实现，以及随包提交和原审计数组。

复算使用[输入登记](inputs_manifest.json)的明确观测版本，不可用同名新观测替代。材料标签与 Fresnel 未见源保持离线，公开端口目标选点由封存回执决定。结果读档顺序为 summary、逐案 CSV、原物理审计 NPZ。具体执行见[复现](REPRODUCE_ZH.md)。

- [公式、符号与有限差分](MATH_ZH.md)记录实盒闭式极值、Hermitian 伴随、共轭对称性。固定材料的 2-范数好转不能替代逆问题的共轭路径等价。
- [Astra 谱审计](ASTRA_REVIEW.md)记录完整全网格范数、谱半径、物理最小奇异值，以及被动非正规反例。
- [本地结果](results/)保留主实验逐案回执、预测、代价和失败日志。Fresnel 原读数、端口校准训练和留出数据均在各自归档保留。

## 可引用结论

- 固定 (X) 的原 Maxwell 极点在标量复 β 左预处理中不变。物理出射符号使同幅负虚部的奇异值有利，实材料 CIE 最小二乘对正负虚部路径给出相同轨迹。D1 的成像作用等价于逐格实权重。
- Austria 长跑没有验证 F1、F1-PC 或 D1 能稳定绕开错误材料状态。首阶段固定共同 β 时已经看到联合能量下降而材料背景误差上升。D2 的六条完整长程均在 α=0 时通过三项门，等 CPU 前缀为 0/6。
- D1 的盆地联合通过为 0/90，Soft 为 2/90，D2 为 13/90。等 CPU 下 D2 为 4/90，来自三个 R13 对象。Fresnel 留出场相对 Soft，D1 为 3/6，D2 的等 CPU 为 0/6。证据支持 D2 的局部收益及明确计算代价，独立通用算法结论不成立。

[逐案证据](results/evidence_summary.json) · [记账](results/cost_ledger.json) · [公式复核](MATH_ZH.md)
