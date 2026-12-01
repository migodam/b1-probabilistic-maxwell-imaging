# Part 2 复算入口

先读 [原任务](ORIGINAL_REQUEST.txt)、[数据合同](DATA_CONTRACT_ZH.md) 和 [求解器合同](FROZEN_SOLVER_ZH.md)。确认集的细格材料和干净盲场只交给采集与评分过程。反演进程的输入目录仅有 `online` 子目录。

## 依赖和输入

在完整 Inv_SLAM 工作树中运行各脚本，`assets.py` 默认从原 Track A 和 TAP campaign 查找盘元 VIE、CUDA FFT-TSOM 及 cuDSS 包装。独立代码包把相同原实现放在 `inherited/track_a` 与 `inherited/tap`，保持相对路径即可。需 Python、NumPy、SciPy、Torch、Matplotlib、CUDA 与 cuDSS 0.4。用 `TRACK_A_CUDSS` 指明与原代码 ABI 相同的库。XINAN 台式测量脚本读取实际 RTX 4060 的设备和内存信息。

旧 Track A 的原输入正演回执和离线文件沿用其[公开发行](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/hc-cie-track-a-20261130)。本轮 `dataset_multiband` 另含 26 件材料的公开复场、离线细格参考、盲源和采集记录。数据生成须从有授权的完整数据树运行。直接复算用本轮封存的复场，省去重新采集。

## 原算子和求解器

以下命令在本目录运行。带 `--device cuda --backend cudss` 的行产生可与同卡报告比较的时间。

```bash
python -B verification/check_engine.py --device cuda --backend cudss --output verification/engine_cuda_replay.json
python -B verification/check_inversion_physics.py --device cuda --backend cudss --output verification/inversion_physics_cuda_replay.json
python -B verification/check_support_dimensions.py --main /path/to/track_A/dataset --contrast /path/to/track_A/dataset --output verification/support_dimensions_replay.json
python -B benchmark_engine.py --data /path/to/track_A/dataset --output results/replay_solver --panel main --exclusive
python -B benchmark_engine.py --data /path/to/track_A/dataset --output results/replay_solver --panel contrast --exclusive
python -B benchmark_engine.py --data /path/to/track_A/dataset --output results/replay_solver --panel scaling --exclusive
python -B summarize_solver.py --solver results/replay_solver --out results/replay_analysis
```

`--views 6:96 6:128 8:128 10:160 10:192` 可按视图分批。原 Track A 的主组及压力组可合并到同一 `--data` 树，其公开发行内保留对应 `online` 和 `offline` 文件。若本地分开存放，在支撑计数命令中分别给出 `--main` 和 `--contrast`。时间排名使用同机空闲窗口，`--exclusive` 对实际作业作 CUDA 客户抽样。根据原残差、实际峰值内存和已完成右端数区分迭代停机与显存预算淘汰。

峰值 16 的同因子重启配对、内存算法和单独汇总命令见 [补充测试合同](FOLLOWUP_RESTART_ZH.md)。

源批量对照将每个对象的发射源共用同一因子。跨对象对照固定源工作区，另测独立 CUDA 流同时起步与错开起步。两个实验的运行命令与全波审计见 [并行与计时](BATCH_PARALLELISM_ZH.md)。

## 公开反演和独立评分

```bash
mkdir -p dataset_online/online
cp dataset_multiband/online/*.npz dataset_online/online/
python -B reconstruct_part2.py --online dataset_online --out results/replay_inverse --cohort main --settings FROZEN_INVERSE.json --exclusive
python -B score_part2.py --data dataset_multiband --predictions results/replay_inverse --out results/replay_score --cohort main --workers 3
python -B summarize_inverse.py --run-roots results/replay_inverse --scores results/replay_score/metrics.csv --dataset dataset_multiband --output results/replay_analysis --plots
```

公开反演封存每频的逐候选实材料和复端口。逐案复核时，读取归档的 `selected_index` 与 `f{frequency}_candidate_*`，由后者重算实际训练误差。评分另行从未见 16 发按原无损方程计算复场并验证逐源真残差。原轨迹和盲场原数组随结果保存。带噪和干净留出误差分别保留。计分不改变公开选择器。

`summarize_inverse.py` 读取每份 `metrics.csv` 及同目录的 `frequency_metrics.csv`，输出逐视图成绩、同物体配对恢复率差和逐频材料门报告。形状族、曝光与对比度分层由封存评分生成。压力组的速度与逐法失败原因由 `summarize_solver.py` 从原始 GPU 回执汇总。

在单个视图的 144 条预测和独立盲评齐备后，可给 `summarize_inverse.py` 指定 `--views 6:96` 单独汇总。另用 `diagnose_sealed_candidates.py --data dataset_multiband --predictions results/inverse_r07/6_96 --scores results/score_r07_6_96/metrics.csv --view 6:96 --out results/candidate_check.json` 对已付末频候选分材料门和来源，只用于离线解释。

对 8λ 视图可给上述候选诊断指定 `--view 8:128 --topology`，并传入对应 8λ 预测和评分目录。输出额外记录两条 DBIM 路线在同一 128² 网格上对真实闭合空区的填充。

`development_retention.py` 和 `development_joint.py` 限定两件开发材料，分别用于固定候选池的低频重排和双频方向修复。后者先封存匹配预算的两臂，再加载离线参考。

### 开发材料的跨网格诊断

`--source` 为一份已封存 DBIM 开发解的文件前缀。同行的 `.json` 保存合同，`.npz` 中的末频材料提供共同起点。`--reference-only` 用粗格面积平均真材与干净数据做离线分解，保存每个复场分量和交叉项。普通模式先从共同出发点选步，再用粗格面积平均真材和独立 16 发评分。

```bash
python -B development_grid_defect.py --data dataset_multiband --source results/inverse_dev_r05/part2_dev_8l/128sq/sparse/dbim --out results/development_replay/8_128_to_192 --refined-side 192 --fractions .125 .0625 .03125
python -B development_grid_defect.py --data dataset_multiband --source results/inverse_dev_r05/part2_dev_8l/128sq/sparse/dbim --out results/development_replay/8_128_truth_split --refined-side 192 --reference-only
python -B development_resolution.py --data dataset_multiband --out results/development_replay/born_1_3lambda --born-only
python -B development_resolution.py --data dataset_multiband --out results/development_replay/dense_edges --dense-edges
```

Born 对照在 256² 原采集网上以开发真材施加一、二次无损散射，保存与干净全波场对照的两阶复场、噪声尺度与逐源电流范数比。密频对照用对应频带粗格的面积平均真材，保存原全波场和独立 16 发误差。两条均仅访问开发例。

### 1λ 总场暖启对照

先封存两种照明的独立首频预测，再运行相同的 8λ 密接力 DBIM 到末频。两次均用 Mac CPU，正式 RTX 4060 路线保留原公共暖启。

```bash
python -B development_warm_seed.py --data dataset_multiband --out results/development_warm_replay --settings FROZEN_INVERSE.json
python -B development_warm_seed.py --data dataset_multiband --out results/development_warm_replay --settings FROZEN_INVERSE.json --propagate-only
python -B make_development_figure.py --data dataset_multiband --warm-dense results/development_warm_replay/dense_8l --out figures
```

用冻结的原暖启在 RTX 4060 跑两件密集开发路线。后一条评分可在 CPU 上运行，逐频保留独立 16 发误差。

```bash
python -B reconstruct_part2.py --online dataset_online --out results/replay_cuda_dense_dev --cohort development --views 6:96 8:128 --schedules dense --methods dbim --settings FROZEN_INVERSE.json --exclusive
python -B score_part2.py --data dataset_multiband --predictions results/replay_cuda_dense_dev --out results/replay_score_dense_dev --cohort development --views 6:96 8:128 --schedules dense --methods dbim --stage-holdout
python -B make_development_figure.py --data dataset_multiband --predictions results/replay_cuda_dense_dev --scores results/replay_score_dense_dev/frequency_metrics.csv --out figures --dense-cuda
```
