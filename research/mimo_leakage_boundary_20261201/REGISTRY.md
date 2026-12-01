# 新数据与算子登记

以下登记随本轮独立目录发布。所有新观察为合成标量 TM 的真实加载状态，不同频率、加载、噪声档和网格均按装配配对计数。

| 观测版本 | 物理合同与独立性 | 在线数据 | 独立评分及复算 |
|---|---|---|---|
| `g1_32_f400_perimeter8_legacy_disk_anchor_v2` | 六件新生成独立低对比材料，每件两个局部串联阻抗；400 MHz，32²，八口圆周，直接八链／锚定三链 | `results/gate1/blind_reads.npz`、`public_protocol.npz` | `scoring_truth.npz`、[联立波审计](review/gate1_audit.json) |
| `mlb2_8p_32_f400_f460_drift_hidden_shell_dev_v1` | 12 个开发装配；每件 20 个外围等级，同一材料跨频／档配对 | `results/dev_observed.npz` 和公开标定 | `dev_offline_labels.csv`、`dev_offline_arrays.npz`、[阈值四折回执](results/threshold_frozen.json) |
| `mlb2_8p_32_f400_f460_drift_hidden_shell_test_v1` | 36 个新种子装配；每件 20 档，独立于开发和公开标定 | `results/test_observed.npz` 和公开标定 | `test_offline_labels.csv`、[逐案预测与物理标签](results/test_scored.csv)、[独立诊断审计](review/diagnostic_audit.json) |
| `mlb2_8p_32_64_96_f400_f460_mesh_v1` | 从前述装配预取三件、十个等级；原网格与独立细网格采样，非新对象 | 只用于本轮离线物理对照 | [逐网格结果](results/refinement.csv)、[联立波审计](review/gate2_audit.json) |
| `mlb2_3chain_bridge_f400_f460_v1` | 预取两个装配，每件三个外层状态与两频；相邻和分散三链及直接八链配对 | `results/gate2_virtual/waves.npz`、`public_protocol.npz` | [直接／相邻三链评分](results/gate2_virtual/scores.json)、[分散／高能量评分](results/gate2_virtual_spread/scores.json) |
| `mlb2_annulus_hidden_adversary_f400_f460_v1` | 一组公开合成目标／空气规格，20 个全外层 box 对照；两端各自调外层，频率和加载共用实物参数 | 独立数值反例，不进入 ROC | [合同](theory/ATTACK_CONTRACT.md)、逐档 `theory/refits/`、[独立复算](review/attack_audit.json) |

逐条件完整的匿名读数标识保存在观察文件的 `id` 键，观察标识和装配／条件的对应只在离线 CSV 中。公开校准的标准件与重复空场写入 `results/calibration.npz`。

| 算子条目 | 物理路径及计费 |
|---|---|
| `mlb2_loaded_vie` · [LoadedVIE.setup/acquire](simulation/loaded_vie.py) | CPU，等面积 TM disk-pulse 及互易馈口。计材料分解和每个加载边界的电流解，可切换对照联立 \(J,I\) 解。父算子为 `mcomp26_loaded_response`。 |
| `mlb2_anchored_virtual` · [三链恢复](simulation/measurement.py) | CPU，在已知独立、两两和物理锚定的互易负载上拟合功率波。另列发射能量、驻留、校准和留出；测量 Jacobian 传播到离对角阻抗。 |
| `mlb2_held_band_warning` · [在线检测](diagnostic/online.py) | CPU。读公开标定和匿名两频波，从 400 MHz 选择候选，预测保留频段和耦合终端。不读试样等级。 |

父来源是公开的 [材料补偿研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_material_compensation/) 与 [算子实验手册](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/)。本轮对只耦合间接节点的 Virtual VNA 协议新增一项规范勘误。五个间接口共同翻号仍精确等价，已校准跨界耦合才提供绝对参考。对历史 24 口物理系数未作更改。
