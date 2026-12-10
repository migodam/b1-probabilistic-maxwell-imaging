你是本项目（/Volumes/migodam's-external-brain/Research/Inv_SLAM）的实验工程师与科研审计员。请严格遵守 AGENTS.md 约定，新建独立目录保存所有新代码、证据和报告，严禁修改或覆盖现有 V5.1 / 2026-12-09 归档文件。

【目录隔离】
- 代码与报告：research/port_maxwell_fair_controls_20261210/
- 缓存与大文件：.artifacts/port_maxwell_fair_controls_20261210/

本任务包含两个互相独立、均可在单轮内彻底闭环的审稿公平对照子实验：

\====================================================================
子实验 A：Port–Maxwell 共享开路复用 vs 优化版 Woodbury / Block-LU Waveport VGF 同机计时
\====================================================================
【要检验的物理与计算主张】
现有 timing.py 的 16.36×–59.70× 加速是针对“每个编码独立重解一次体方程（precompiled_waveport / waveport_volume）”测得的。审稿人指出：一个懂数值代数的 Waveport VGF 实现也可以先对共享开路/基准体积算子做一次 LU 分解，再借助低秩 Woodbury 端口更新处理 K 个编码。我们需要在完全相同的硬件与单线程策略下，定量测出：
1\. `naive_per_code_vgf`：逐码独立编译与逐码体求解（现有 timing.py 基线）；
2\. `woodbury_block_vgf`：真正优化后的 Waveport VGF 实现——每次材料步对共享基准体积算子 (I - G_oc X) 或 (I - G_0 X) 仅做一次 LU 分解，复用同一因子分解对端口低秩更新矩阵与主动源求所有 K 个编码的加载场与材料切算子；
3\. `port_maxwell_oc_reuse`：Port–Maxwell 共享开路港空间复用（现有 cached_schur / Theorem 4.3，先解一次 N 列开路场 E_oc，再用纯 N×N 端口代数生成全部 K 码的波与切算子）。

【实验合同】
- 复用 research/port_maxwell_highq_parasitic_20261209/timing.py 的 \_single_thread_policy()、硬件描述与完全相同的物理模型：
&#x20; (1) `closed_modal`（N_A=4, N_B=8, K=10/15/20, 6^3 材料体素，直接读 .artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/contract.json 与 legal.npz）；
&#x20; (2) 3D Vector PEC（N_A=4, K=10/30/60）与 2D TE（K=10/30/60），严格沿用 timing.py 与 parent benchmark.py 的模型构造。
- 严格数值等价验收：三种方法输出的全部 K 个编码的复散射波矩阵与完整材料 Jacobian 切算子相对误差必须全部 < 1e-13（实测并打印最大值）。
- 分别报告：
&#x20; \* 离线空腔预计算耗时（s）与内存占用（MB）；
&#x20; \* 单次材料更新步（含波 + 完整材料 Jacobian 切算子）中位耗时（ms，重复 >= 7 次去首轮预热）与加速比（分别报告相对 naive_per_code_vgf 和相对 woodbury_block_vgf 的净倍率）；
&#x20; \* 明确揭示 Port–Maxwell 相对 woodbury_block_vgf 是在“端口空间 Schur 切算子代数复用（省去每码体网格内积或缩小低秩更新维度）”上仍有净加速，还是两者在同阶复杂度下相当（如实报告，绝不美化）。

\====================================================================
子实验 B：Regime III 宽带第三臂“固定总采集时间”公平对照（修正 Table 3 审稿质疑）
\====================================================================
【要检验的物理与计量主张】
原 Table 3 按“相同每激发积分倍数（1×/2×/4×/16×）”对比双臂（2 个串联开关态：0 Ω / 24.9 Ω）与三臂（3 个串联开关态：+ 68.1 Ω 或 + 0.5 pF）。审稿人指出：三臂比双臂多扫 1 个串联状态，在相同每激发积分时间下总采集时间更长（约 1.5× 甚至叠加开关切换开销）。本实验在\*\*严格相同的总采集墙钟时间 T_total\*\*下重新对决双臂与三臂！

【实验合同】
- 100% 复用 research/port_maxwell_regime3_dispersive_closure_20261209/ 的 6 个耦合 RLC 负载（2 端口 3 个 + 4 端口 3 个，0.5–4.0 GHz，141 频点）与现有模型/求解器（branch_model.py, branch_common_gls.py, branch_study.py, simulate.py）。
- 建立显式物理采集时间模型：
&#x20; T_total = N_arms \* (t_sw + N_freq \* N_ports \* t_dwell)
&#x20; （其中双臂 N_arms = 2，三臂 N_arms = 3；注意固定背景/目标 5-shunt 共享开销可分别报告“仅计串联臂时间”和“含完整 5-shunt + 串联臂整套扫描时间，即 7 态 vs 8 态”两种口径！）。
- 在等总时间 T_total 约束下，双臂自动获得更高的单点驻留时间 t_dwell（从而噪声标准差 sigma 更低：按 sqrt(t_dwell_3arm / t_dwell_2arm) 精确缩放！）。
- 扫以下配对条件：
&#x20; \* 开关切换+弛豫开销 t_sw ∈ {0 ms（理想零切换）, 5 ms, 20 ms（保守 MEMS 弛豫）}；
&#x20; \* 总串联扫描时间预算对应三臂等效积分倍数 ∈ {1×, 2×, 4×, 16×}（双臂按等总时间精确算出更高的实际积分倍数，如理想零切换下双臂享 1.5×/3×/6×/24×，或整套 7 态 vs 8 态口径下享 8/7× 更高驻留时间）。
- 在相同噪声种子、相同固定协方差局部 GLS 与全带 GLS 下，对比：
&#x20; 1\. 双臂 0/24.9 Ω（逐频 & tracked + band-smooth GLS）；
&#x20; 2\. 电阻 68.1 Ω 第三臂（local GLS & band GLS）；
&#x20; 3\. 电容 0.5 pF 第三臂（local GLS & band GLS）。
- 输出 2p/4p 最差裸 q 面 ΔY 误差、竞争被动根频点数、错分支频点数与等总时间收益曲线图。

【交付物】
- 完整脚本、evidence/\*.csv（含 timing_woodbury_comparison.csv 与 r3_equal_total_time.csv）、出版级对比图 figures/\*.png/.pdf；
- 中文审计报告 research/port_maxwell_fair_controls_20261210/REPORT_ZH.md 与 HANDOFF_ZH.md，给出可直接写入 V6.2 报告的精确数字表与诚实边界。
