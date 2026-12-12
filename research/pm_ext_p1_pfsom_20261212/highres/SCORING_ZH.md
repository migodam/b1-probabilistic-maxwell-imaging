# A 组四频测量的计时、复波与体积评分

[在线合同](FREEZE_ZH.md) · [父轮数据与复算包](../../port_maxwell_highres_3d_benchmark_20261211/HANDOFF_ZH.md) · [母论文运行轨迹的 48 秒前缀](evidence/archive_prefixes.csv)

## 先看配对结果

在 70 与 80 dB，PF-SOM 相对于逐码 SOM、FFT-TSOM 的全图误差、内部相对误差、IoU 和 H2 各改善 6/6 件。两条逐码臂每次只完成包含初值在内的三个四频合格点，所有估计在 0.30 阈值下支持为空。PF-SOM 能完成 6–9 个合格点。这个预算下的结果混合了电流空间和到达迭代阶段的差异。

对同轮重跑的 DBIM–LM 和无源 Fisher，PF-SOM 两档全图和 IoU 都只改善 2/6 件。背景全部改善，内部全部恶化。交叉棒 70 dB 的全图误差从 DBIM–LM 的 0.9631 降至 0.8537，IoU 从 0.1684 升至 0.3973，内部误差却从 0.6555 升至 0.8519。空心立方体同档的 H2 从 57.92σ 增至 97.74σ。局部材料和波预测须分开判断。

PF-SOM 相对本轮 DBIM–LM 的 H1、H2 在 70 dB 各改善 4/6 件，80 dB 各改善 5/6 件。若换成同机归档 48 秒前缀，H2 两档都只改善 1/6 件。70 dB 入选点的 DBIM–LM CPU 时间中位为本轮 9.74 秒、归档 41.45 秒。原归档长预算按停止条件计，70 dB 中位 265.25 秒，DBIM–LM 的全图误差为 0.3210。当前数据不足以把短预算的波优势归于稳定的跨频恢复。70 dB 下按热噪归一的 H2 中位数较低，同时按各件扣空后信号归一的 H2 中位数较高。不同分母会改变跨样本的中位数顺序，每件内的排序保持。

60 个新端点的已入池原方程残差最大 4.34×10⁻⁷，缓存的匹配电流重构端口相对误差最大约 1.09×10⁻⁸。合并历史前缀后的 84 份独立预测重解最大缺陷约 1.98×10⁻⁶。入选都在 48 秒以内，算子调用返回比截止最多晚 6.39 秒。空心体在串行重放后，两档、两条基线均有合格点。另有五次失败重放记录，单臂实付时间相加 256.24 秒，首轮缺失时间另计。仅看首轮齐备五件，PF 对两条重跑基线的全图和 IoU 两档各胜 2/5，内部 0/5，背景 5/5。

## 三种预算分开读

主表采用本轮 M4 重跑的共同 **48 秒在线墙钟**。每臂另有同一份 **48 秒采集**，包括 2.4、3.0、3.6、4.2 GHz 四个训练频点。24 个码在每频采 4 种激励，每个互易对只取上三角记录的固定方向。训练严格使用原 `coded` 波和名义端接，保留母论文真实器件误差、粗细网差异和热噪。数据由 Inv_SLAM 生成，六件体模早已用于母论文。70、80 dB 沿用每件同一噪声方向，独立样本数始终为六。

| 读数 | 数据来源 | 用途 |
| --- | --- | --- |
| 48 秒重跑 | 在线 `fit/` 记录的全波候选、状态缺陷、已付费时间和实际停机时间 | 五个主要算法的同机配对 |
| 48 秒历史前缀 | 父轮 `trajectories/` 的原 `pm_one_stage`、`vvna_passive_cov`，表中改记 `pm_archive`、`vvna_archive` | 检查同机不同并发条件对截止点的影响 |
| 父轮 fast 和 full | 按原封存预测独立重算 | 区分原论文的 40 次试点评估与后续盒约束 GN 等运行阶段。两者均无本轮 48 秒墙钟限制 |

历史前缀从首个四频候选开始记录，父轮 `reconstruct.py` 的 `record` 先完成材料全波求解及原方程复核，随后记录时间。轨迹计时含前两个低频阶段和适用的网络拟合。取最后一个时间不超过 48 秒的已接纳候选，保留下个候选的时间。全部 24 条都有完整括区，最晚首点为 37.327 秒，按时点数为 2 至 37 个。历史前缀没有每一步单独的残差或恰在超时时的调用记录，这两列留为 NaN。所有前缀均重新完成原全波复算。历史轨迹的计算负载变化很大，单凭这些读数不能推断单核提速。

`seconds` 和 `cpu_seconds` 对应入选点。新运行的 `wall_total`、`cpu_total` 计至实际返回，包含落选点和跨截止调用，`overshoot_seconds` 给出超时。网络在线拟合时间 `stage1_seconds` 已在计时内。无源网络逐频外折只用其余五件已实际运行的留一码交叉验证，离线分摊另记 `stage1_wall_s_allocated_cv`。夹具装配 `fixture_shared_setup_seconds` 可供多件复用。独立五频再求解的 `prediction_seconds` 在算法截止之后，`charged_seconds` 将其与入选时间相加，`wall_with_forecast` 则与整段实际返回时间相加。不同阶段的 CPU 和墙钟应分列。

## 评分如何保护留出

`forecast_a.py` 读取入选材料、合法设计和名义端接，调用父轮 `reconstruct.estimate`。每份重新存入 4 频 × 16 × 16 训练端口全阵预测、4 频 × 24 码 × 2 新探头 × 4 源的 H1，以及 4.6 GHz 下 24 码 × 4 × 4 的 H2。H2 只计上三角。预测阶段不读留出实测、真实开关偏差或真材。所有方法都通过原物理缺陷上限 10⁻⁵，并核对时间、材料盒和选点记录后才写封存清单。评分和绘图均在核验完整清单后读取 `vault/`。这些是公开材料上的留出复波复测。

连续材料误差用 24³ 真材按 2×2×2 体积平均后在 12³ 算相对 L2，另报粗材料分段常数延拓至 24³ 的相对误差。目标内部要求对应 8 个细体素全为正，纯背景要求全为零。内部相对 L2 排除混合边界，背景列为绝对对比度 RMS。IoU 用 24³ 上的对比度 ≥0.30，另列 0.20 至 0.50 每隔 0.05 的阈值。按原评分器保留全部细网比例与内部、背景体素数。

设预测、测量、清洁波、空场分别为 p、y、c、b，σ 为单实轴标准差。H1 每件计 768 个复数，H2 计 240 个。以下每项在复数域直接求差，没有事后增益或相位拟合。

| 逐件表后缀 | 口径 |
| --- | --- |
| `sigma`、`clean_sigma` | RMS(p−y) 或 RMS(p−c) 除以 √2 σ |
| `raw_relative`、`raw_clean_relative` | ‖p−y‖/‖y‖ 或 ‖p−c‖/‖c‖ |
| `contrast_relative`、`clean_contrast_relative` | ‖p−y‖/‖y−b‖ 或 ‖p−c‖/‖c−b‖ |

`replayed_raw_objective` 用留出预测流程一并重算的四频原波上三角和原材料正则，除以 2×1920。两阶段优化器的 `objective` 使用其网络目标，可单独查看。每档噪声分别汇总六件的中位数、均值和有效数，另列同物体配对差的中位数。增益正值统一表示 PF-SOM 更好，容差 10⁻¹⁰ 内为平。体积比不作单调胜负比较。

## 复现

将父轮 CPU 复算包按原层级放到 `.artifacts/port_maxwell_highres_3d_benchmark_20261211/`，从仓库根目录运行。已有本轮封存预测时直接执行最后两行。完整重跑采用独立空任务目录或独立副本，以免混用已封存文件。原计算机的并发情况会影响墙钟截止时的候选。

```bash
D=research/pm_ext_p1_pfsom_20261212/highres
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 "$D/baseline_a.py"
python3 "$D/run_a.py" --workers 4 --methods pm_one_stage vvna_passive_cov
python3 "$D/run_a.py" --workers 4 --methods pf som tsom
# 只续接首轮没有任何合格点的基线，已有候选会自动跳过
python3 "$D/run_a.py" --workers 1 --methods pm_one_stage vvna_passive_cov
python3 "$D/forecast_a.py"
python3 "$D/forecast_a.py" --seal
python3 "$D/score_a.py"
python3 "$D/plot_a.py"
```

## 表和图

- [逐件记录](evidence/scores.csv)、[六件汇总](evidence/summary.csv)、[逐件配对增益](evidence/pairs.csv)、[配对汇总](evidence/paired_summary.csv)和[时间分解](evidence/timings.csv)使用同一份[预测清单](evidence/sealed_predictions.json)。训练电流缓存只取独立预测时 16 个实际训练驱动的开路列，再以同一材料的阻抗矩阵转至匹配波参考。保存前要求相对端口重构差 `matched_current_max_relative_gap` 不超过 2×10⁻⁶。缓存供离线投影复用，可从入选材料和父算子重建。
- [历史前缀敏感性](evidence/archive_sensitivity.csv)对比重跑和归档前缀，差值方向统一为重跑减归档，并记录主指标相对 PF 的排序是否翻转。[父轮 fast/full 逐件结果](evidence/parent_fast_full.csv)及[汇总](evidence/parent_fast_full_summary.csv)只供历史对照。
- [连续材料和留出复波](figs/outcomes.pdf)、[合格候选时间轴](figs/timing.pdf)。每个时间刻度是原方程复核后的入池时间。菱形对应最终选择，叉号为求解器返回时刻。
- [70 dB 三切面](figs/slices_70.pdf)及[体积](figs/volumes_70.pdf)，[80 dB 三切面](figs/slices_80.pdf)及[体积](figs/volumes_80.pdf)。所有切片共用 0–5.5 的连续色标，切面沿用父轮规则。若四立方体或交叉棒的中心切面几乎没有支撑，则统一移至相邻有效层，图中列出每轴的粗格层号。体积图对两层壳和空心体统一剖开朝向视点的一角，完整体积用于 IoU。三种面色只区分朝向。

## 空心立方体的超时

首轮该件的两条基线在两档噪声下均未留下四频合格点。首轮异常退出时没有逐端点完整计时，[恢复表](evidence/recovery.csv)中保留空白。随后的双进程重放保存了计时和停止阶段。只有新的独立 48 秒运行按时到达四频后，材料及波才可进入六件主表。重放没有复用失败点，先前尝试是实际额外计算开销。为隔离不同并发条件造成的影响，另列[首轮齐备五件的配对差](evidence/first_pass_paired_summary.csv)，保留相同的六件主比较方法和计分规则。复算这两张表需同时保留 `first_round_files.txt`、`failures/` 及 `baselines.log`、`replay.log`、`serial*.log`。
