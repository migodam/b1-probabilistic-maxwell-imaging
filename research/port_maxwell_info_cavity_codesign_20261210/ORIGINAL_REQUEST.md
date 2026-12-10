# V7 委托原文

你是本项目（/Volumes/migodam's-external-brain/Research/Inv_SLAM）的下一阶段探索研究员（本实验属于 V7 / 下一篇核心方法探索，严禁改动 V6.1/2026-12-09 既有归档文件）。

【目录隔离】

- 代码与报告：research/port_maxwell_info_cavity_codesign_20261210/
- 缓存与大文件：.artifacts/port_maxwell_info_cavity_codesign_20261210/

【核心科学发现与要检验的新主张】

V6.1 第 6.2 节揭示了一个极有深度的物理折衷：在 80 dB SNR 下，`Near-field Open PEC` 的首返程双程回波为 -26.29 dB，但可检测材料方向数高达 **86**；而 `Dual-band Closed PEC` 虽然回波更强（-24.82 dB，高出 +1.46 dB），可检测材料方向却锐减至 **53**（少了 33 个方向），因为高 Q 闭腔将能量高度集中到少数谐振模式，牺牲了空间照射场多样性。

因此，单纯以“最大化回波强度”来设计成像腔是次优的。我们提出一个新的联合腔体–负载信息论设计准则：

max_{cavity geometry/damping, port placement, 3-state loads} Phi_info(SNR) = log det (I + M^T M)

（其中 M = s_x P C_n^{-1/2} J 为含热噪声与开关容差白化的材料敏感度算子，并同步追踪目标 SNR 下的有效材料秩 r_eff = #{i : sigma_i(M) >= 1}）。

我们要检验的核心假设是：**能否通过联合优化腔体几何纵横比/非对称微扰、适度壁面/端口阻尼 Q 值与寄生端口位置/三态负载，构造出一种“中 Q 多模混响/适度阻尼成像腔”，同时打破“开腔缺回波（70 dB 弱）”和“高 Q 闭腔丢空间秩（80 dB 少 33 维）”的双重瓶颈？**

【实验设计】

1. 复用 research/port_maxwell_highq_parasitic_20261209/ 中的 geometry.py、geometry_scan.py、link_budget.py 与 forward/model 引擎，严格保持相同的物理基准：N_A = 4 主动端口、N_B = 8 寄生端口、K = 20 三态码、Ron = 2 Ω、one-way loss = 1 dB、12 s 总采集时间、3.00 GHz 成像 + 3.36 GHz H2、6 个独立 3D 目标（6^3 网格）。
2. 建立至少 4 类腔体物理族进行系统 Pareto 扫描（目标函数直接算 Phi_info = log det(I + M^T M) 与 r_eff，分别在 70 dB 与 80 dB 两个工作点评估，而非仅看回波 dB）：
   - 族 1（基线）：现有 `Near-field Open PEC` 与 `Dual-band Closed PEC`；
   - 族 2（Q 值/阻尼可控闭腔）：通过受控腔壁等效损耗或耦合孔径/匹配阻尼调节等效 Q ∈ {15, 30, 50, 80, 120, 150, 250}，精确绘出 “等效 Q — 双程回波 dB — logdet(I+M^T M) — 70/80 dB 有效秩 r_eff” 的倒 U 型最优窗口；
   - 族 3（模式简并破缺/非对称多模腔）：打破规则长方体对称性（如优化三维纵横比使多个高阶模在成像频点邻域密集重叠，提升模态重叠度 Modal Overlap Factor M_OF ~ 1–3）并优化 8 个寄生端口与 4 个主动端口的空间排布；
   - 族 4（面向 Phi_info 的负载相位优化）：在最优腔体上将三态负载相位从固定默认态优化为最大化 log det(I + M^T M) 的无源可实现 3 态（满足相同 Ron = 2 Ω 物理损耗约束）。
3. 端到端闭环 3D 成像验证（拒绝只看代理指标！）：
   - 从上述扫描中选出 1–2 个在“空腔先验指标 Phi_info(70 dB) + Phi_info(80 dB)”上占优的候选腔体（严格使用空腔物理指标盲选，绝不可偷看 6 个测试目标的重建结果调参！）；
   - 在完全相同的 6 个独立 3D 目标、相同 12 s 采集时间、相同 DBIM 求解器与正则化下，实跑 70 dB 与 80 dB 的一步法 Port–Maxwell 3D 成像（以及 75 dB 下叠加 ±1° / ±2° 开关相位误差的鲁棒性测试！验证中 Q 多模腔是否同时比高 Q 闭腔更抗开关相位误差！）。

【交付物】

- 完整脚本、evidence/*.csv（pareto_echo_vs_logdet.csv, optimal_cavity_3d_scores.csv, phase_robustness_comparison.csv）；
- 出版级核心图 figures/*.png/.pdf：（1）回波强度 vs 有效秩 / logdet(I+M^T M) 的 Pareto 前沿与 Q 值倒 U 曲线；（2）最优信息腔 vs 现有高 Q 闭腔 vs 开腔在 70/80 dB 下的 6 目标 Rel-L2 / IoU / H1 / H2 及 ±2° 相位鲁棒性对比；
- 中文可行性裁决报告 research/port_maxwell_info_cavity_codesign_20261210/REPORT_ZH.md，明确回答该方向是否具备独立顶刊新方法潜力。
