# RTX 4060 源批量与端到端费用

8λ／128² 固定材料中，64 发的九点支撑法每批实际使用 32–40 列，中位 37.5 列。全格同方法每批 19 列。6λ／96² 支撑法已达到 48 发一次提交。8λ 当前批宽受 384 MiB 的求解工作区参数和每列估算内存限制。卡上其他用途另计。 [首三个正式视图的逐条计时](results/analysis_first_solver_8_128_r07/solver_results.csv)

2026-12-02 00:39 新加坡时间附近，在不改变当前反演条件的情况下做了 25 次只读设备采样。显存使用中位 916/8,188 MiB，GPU 执行内核时间比例的中位数为 9%，均值 36.08%，范围 0%–95%。采样期间 16 次低于 20%。采样只覆盖当时的短暂窗口。计时事件从整次求解的开头记录到结尾，因此会经过 CPU 提交和同步间隔。原始利用率可反映整体忙闲，算力或带宽瓶颈需要分解各内核和主机时间。 [设备采样](verification/8lambda_live_gpu_telemetry_20261202.json) · [NVIDIA 指标](https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization)

已封存的 8λ 密接力 DBIM 开发例共 114.43 秒。分项为首频 9.45 秒，后续数据及端口准备 5.05 秒，建因子及求解器设置 8.61 秒，调用全波求解 88.69 秒，其余约 2.63 秒，含数组写入。末频一段 49.85 秒中，全波求解调用占 44.44 秒。全部求解调用内的 CUDA 事件累计 88.63 秒，几乎等于整段调用墙钟。GMRES 每四步要把 GPU 上的收敛判据传回主机。当前计时包含这类同步，适合确定优化所及的墙钟范围。 [RTX 4060 开发例原计时](results/inverse_dev_dense_r07/part2_dev_8l/128sq/dense/dbim.json)

## 同卡配对设计

8λ／128² 与 10λ／192² 各测试原主组编号 0–3，包含四种几何。选三个 Krylov 工作区上限 384、768、1,024 MiB。每材料一次 cuDSS 分解，三种设置和正伴随均复用。所有候选同原入射、任意伴随、原方程、逐列 \(10^{-8}\) 容差和 192 步迭代帽。固定材料先用四列预热，每设置实测三次，循环换序。报告实际批宽、正/逆 FFT 数、三角求解数、整体墙秒、整卡峰值和资格。较大的批可能让同批易收敛列多执行几步，因此将运算次数和墙钟一起判读。

另从封存的 8λ 开发路 6λ 阶段材料出发，每设置执行同一个无损 DBIM 更新。包括数据读入、端口构造、GPU 搬运、正向和伴随、两次固定共轭梯度迭代、更新后原全波验收及结果搬回。实际材料和复场数组保留作跨批数值比较。

```bash
python -B gpu_batch_ablation.py --data /path/to/track_A/dataset --online dataset_online --warm results/inverse_dev_dense_r07/part2_dev_8l/128sq/dense/dbim.npz --out results/source_batch/MEASURED.json --exclusive
python -B summarize_gpu_batch.py --input results/source_batch/MEASURED.json --out results/source_batch/summary
```

求解器把同批的源作为一维批量交给二维 FFT，稀疏三角求解用同一因子处理整批矩阵右端。10λ／192² 增加 2,048 MiB 一档以覆盖 72 发。每次实际批宽仍受源数和当时可用显存约束。重建入口与固定材料入口均可用 `--basis-budget-mib` 指定上限，复算不同上限时单独保存输出。

RTX 4060 在 8λ／128² 四件固定材料上，384 MiB 实为 35–40 发／批，768 和 1,024 MiB 都达到 64 发／批。四件合计 36 次正伴随配对全部通过。三个设置的原全域最坏残差分别为 9.36×10⁻⁹、4.03×10⁻⁹、4.03×10⁻⁹。相对 384 MiB 的按对象配对热速比分别为 1.041× 和 1.045×。显存峰值中位 779→932 MiB。在这段热求解内，GPU 忙时中位数为 88.25%、89% 和 90%，正逆 FFT 次数中位数为 7,304、7,424 和 7,424。并批减少了提交批次，也让部分早收敛列多参与几步。 [8λ 实测分项表](results/development_source_batch/r10source/fixed_8_128/summary/BATCH_TIMING_ZH.md) · [逐次原回执](results/development_source_batch/r10source/fixed_8_128/MEASURED.json)

10λ／192² 四件固定材料在 384／768／1,024／2,048 MiB 下每批 15–17／31–35／42–47／72 发。合计 48 次正伴随均过原资格，最大原残差 9.06×10⁻⁹。用 72 发一批时，按件配对热加速 1.43×，热用时中位 7.00→4.85 秒，计入启动的中位时间 13.33→11.66 秒。显存峰值中位 1,076→1,750 MiB，GPU 忙时 75.5%→94.75%，FFT 数中位保持 7,272。 [10λ 源配对与完整 DBIM 步表](results/development_source_batch/r10source/fixed_10_192_and_dbim/summary/BATCH_TIMING_ZH.md)

8λ 开发例一个完整 DBIM 更新的实际源批宽为 28／56／64／64。四档最终材料和端口的最大相对差低于 1.5×10⁻¹⁴，均使用 28,032 次正逆 FFT 和两次 LU。1,024 MiB 的实付中位时间为 13.29 秒，384 MiB 为 14.36 秒。两者均含数据载入、端口准备、切向和伴随以及更新后的无损全波验收。 [DBIM 逐档原回执和改图范围](results/development_source_batch/r10source/fixed_10_192_and_dbim/summary/BATCH_SUMMARY.json)

## 跨对象错开准备和求解

同一进程中，每路有自己的 CUDA 流、材料算子和 cuDSS 句柄。绑定流的算子只等待该流。原全域逐源验收和同材料因子的复用照常执行。cuDSS 的主机 API 调用串行保护，允许已提交的 GPU 工作在各自流上推进。 [NVIDIA 流与线程约定](https://docs.nvidia.com/cuda/cudss/latest/general.html#parallelism-with-streams)

所有活动路先准备各自的 CPU 输入。错开版在前一个对象建好数值因子并进入第一次全波求解时，让下一件开始建因子。队列起步后，由空出的路接下一件。一次运行最多占用指定路数，源的内存上限仍根据设备可用显存执行。记录实际的源批宽，以及各对象准备完成、开始 GPU 阶段、开始第一次全波求解和完成的时间。

用同样四件 8λ／128² 的完整正伴随，比较一路、两路同时起步、两路错开和四路错开。再对四件封存的 8λ 反演运行完整 DBIM 步。每件的各臂共用它的 6λ 预测图。每路源工作区上限为 1,024 MiB，物理精度沿用主表。报告整组墙钟、源批宽、实际活动路数、GPU 利用率、显存、FFT／LU 和原残差。计时包含 CPU 准备、搬运、求解和返回结果。

在四个固定材料的两轮 RTX 4060 实测中，一路、两路同时起步、两路错开、四路错开的整组墙钟中位分别为 22.88、15.77、15.45、14.10 秒。配对速比为 1.00×、1.45×、1.48×、1.62×。四路的实际峰值为四个对象、平均活动路数 2.29，设备显存峰值中位为 2,766 MiB，GPU 忙时中位从单路的 56% 提升到 91%。每种调度皆实际用 64 列一批，每组实付 33,536 次正逆 FFT 和四次数值分解。32 个逐对象配对正伴随都通过，最大原无损方程残差 4.03×10⁻⁹，完整电流相对单路的最大相对差 5.30×10⁻¹⁴。两路首次错开的附加收益约 2%，主要收益来自跨对象重叠。 [四对象逐组表](results/development_async/r11phase/fixed/summary/ASYNC_TIMING_ZH.md) · [时序与设备采样 PDF](figures/async_schedule_fixed.pdf)

四件各执行一次完整 8λ DBIM 更新时，四种调度分别为 46.14、39.18、38.12、35.35 秒，配对速比 1.00×、1.18×、1.21×、1.31×。两路错开使用约 3.18 GiB 峰值显存，四路约 5.37 GiB。四路平均活动 3.22 个对象，GPU 忙时中位 98%，一路为 90%。32 次更新均被原无损目标接受，每组 92,928 次正逆 FFT、八次 LU，逐源最大原残差 8.66×10⁻⁹，输出相对单路的最大差 1.82×10⁻¹⁴。多路测速覆盖一次完整更新，正式多频路线继续按冻结的单任务时限计费。 [四对象 DBIM 逐组表](results/development_async/r11phase/dbim/summary/ASYNC_TIMING_ZH.md) · [DBIM 时序与设备采样 PDF](figures/async_schedule_dbim.pdf)

```bash
python -B gpu_async_ablation.py --kind fixed --data /path/to/track_A/dataset --out results/async/fixed/MEASURED.json --exclusive
python -B gpu_async_ablation.py --kind dbim --online dataset_online --warm results/inverse_r07/8_128 --out results/async/dbim/MEASURED.json --exclusive
python -B summarize_gpu_async.py --input results/async/fixed/MEASURED.json --out results/async/fixed/summary
```
