# 图表复现

直接给 Gemini 读 [五页英文 PDF](Paper_B_Gemini.pdf)。插图和八份主表放在 [ZIP](Paper_B_Figures_Data.zip)。[中文数字与解释](RESULTS_FOR_PAPER_B_ZH.md) 分开保留。

在本目录执行 `bash run.sh verify`，只用 Python 标准库即可从 CSV 核对证书、频谱差和相位。`bash run.sh figures` 依赖 NumPy、SciPy、Matplotlib 与 pypdf，重画 E1 至 E4，连同已有 E5 矢量图生成合并 PDF 和 ZIP。三进制码按文本读取。

在本项目完整工作区或其远端副本中，`JOBS=2 bash run.sh full` 调用原始场核与历史数值输入，缓存默认放在同名 `.artifacts` 子目录加 `_rebuild` 后缀。还需 C++17、支持 CSRAdjacency 的 PyMetis 与 PyTorch。E5 优先使用 CUDA。该模式会更新本研究目录内结果，适合在单独副本中运行。精确复演配平可直接使用 [逐码驻留](data/commands.csv)，跨版本线性规划求解器在等价面上可能选取不同支持。

依赖的只读归档为 `paper_b_absolute_spectrum_20261216` 的 RWG、P7、F3 反应及装配导数，`paper_b_observability_p0p1_validation_20261216` 的冻结设计、F3 所用网格、原目标与读数，以及 `abc_mechanism_audit_20261216` 的 B 系列对照表。对应原始观测见 [既有端口](data/existing_observations.csv)、[成像读数](data/E2_imaging_packets.csv)。新增登记保存在本研究 [观测](data/OBSERVATIONS.csv)、[算子](data/OPERATORS.csv) 与 [数据族](data/COHORTS.csv)。小包只含论文图表。

计算费用分列于 [场解](data/field_costs.csv)、[中间布局](data/E2_ablation_field_audit.csv)、[网格比较](data/E1_mesh_cost.csv)、[配平](data/E1_echo_cost.csv)、[交叉重放](data/E1_crossed_cost.csv)、[边元](data/E1_F3_replay.csv)、[局部谱](data/jacobian_checks.csv)、[全码本](data/certificate_cost.csv)、[方向差分](data/E4_loss_fd.csv) 与 [扫频](data/E5_timing.csv)。共同配平两行对应同一轮计时。方向差分和证人的分步记录为进程内累计值。
