# A　1× 三臂校准的配对合同（2026-12-12）

物理主张和反例见 [开题](CLAIMS_ZH.md)。本轮复用已曝光的 12 件合成负载。六件为实验 4 的耦合 RLC，经 Regime III 和审计 B 重放，另六件由审计 B 生成，2p 和 4p 各有陷波、通带、非共振不等端口各一件。不同频点、噪声、端口及驻留不另计。旧审计已报告三臂宽带和逐点结果。本试验属于已知难例的配对回放。调参不查网表、裸 q 真值、旧估计、外载波或标签。

源为 `.artifacts/port_maxwell_full_audit_remediation_20261211/b_regime3/cases/<ID>/raw.npz` 的 `legal_raw_wave`。12 个完整 ID 及前六件的配对源按下表冻结。

|审计 ID|上游原波|
|---|---|
|b11_n2_dut1__cap+0_a+0_b+0_1x|pmr3c09_n2_dut1__branch_0.5_1x_seed5009|
|b11_n2_dut2__cap+0_a+0_b+0_1x|pmr3c09_n2_dut2__branch_0.5_1x_seed5010|
|b11_n2_dut3__cap+0_a+0_b+0_1x|pmr3c09_n2_dut3__branch_0.5_1x_seed5011|
|b11_n2_notch__matched_1x|审计 B 新网表|
|b11_n2_pass__matched_1x|审计 B 新网表|
|b11_n2_unequal__matched_1x|审计 B 新网表|
|b11_n4_dut1__cap+0_a+0_b+0_1x|pmr3c09_n4_dut1__branch_0.5_1x_seed5009|
|b11_n4_dut2__cap+0_a+0_b+0_1x|pmr3c09_n4_dut2__branch_0.5_1x_seed5010|
|b11_n4_dut3__cap+0_a+0_b+0_1x|pmr3c09_n4_dut3__branch_0.5_1x_seed5011|
|b11_n4_notch__matched_1x|审计 B 新网表|
|b11_n4_pass__matched_1x|审计 B 新网表|
|b11_n4_unequal__matched_1x|审计 B 新网表|

1. 调原 `estimate(common_covariance=True)`，0.5 pF 匹配表征，141 点，0.5–4 GHz。五锚含 off，另存一次 off、B 和 C，1× 每态，σ=1e−4。沿用父程序忽略额外 off。采集为 8 扫、1128 个状态频点，按一次源访问一个发射列再乘 n。实际仪器驻留与切换延迟未给出。实测单进程计算时间单独计，共用局域步骤分别计入各方法，原程序中 local 之后的额外花销归入 band。
2. 保留 local 与 band。新增共用实系数极点 VF，从 local 出发，使用原三臂公共协方差的局部 Fisher 度量精修极点与留数。候选阶 0–8，另含常数、s、1/s 矩阵。极点保留左半平面。以 PSD 约束和 Hamiltonian 穿越检查修正，保留修正前后及各阶失败。仅在完成三臂原波复核的合格候选中以白化残差平方加小样本修正 AIC 惩罚统一选阶。无合格候选记失败。不得以离线标签改变选阶、模型或阈值。
3. 全部估计封存后使用父 `score` 及其原始 q、背景和 X1–X3。每件取全带 100‖Û−U‖F / ‖U−Ubg‖F 的最大值，≤5% 为通过，另报中位误差、X 外载最坏复波、枚举多根和选错代理、绝对见证告警、1× 代价和 CPU 墙钟。主张以 12 件计。无源性本身、第三臂和跨频先验的效果分开。复用同一工况无新增扫描。留出仅作评分，未见波不参与选择。
