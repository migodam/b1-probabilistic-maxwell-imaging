# 四频三维交接清单

## 输入与复算

- 研究主张、材料盒、延拓和算法转移顺序记录在 [FREEZE_ZH.md](FREEZE_ZH.md)，命令与指标定义见 [README_ZH.md](README_ZH.md)。方法入口为 [online.py](online.py)、[device.py](device.py)、[run.py](run.py) 和上一级的 [transfer.py](../transfer.py)。
- 任务制品目录为 `.artifacts/pm_ext_p1_v2_pfsom_breakthrough_20261212/highres/`。取发布包的 `legal.zip` 即可在独立空目录启动在线重放。训练测量已保存在 `legal/` 中，另有 `manifest.json` 记录完整 ID、边界和源对象。高对比测量不依赖访问尚未发布的上游网页。
- 目标清单有 18 个条件各 dbim、root、actroot 三臂，另有 4 个起点条件各 dbim、root 两臂。每个条件的 48 s、300 s 和完整原合同端点来自同一次实付轨迹。CPU 先导只用于估时，另表记录。

## 轨迹与评分

- `final.zip` 中保存每条全精度材料轨迹与独立波预测、被选索引、时间和原物理收据。在线材料字段是 `x_path`，预测字段是 `s_fit`、`h1`、`h2`。`indices` 对应三个预算在接受轨迹上的索引，`unique` 是去重后实际重解的索引。若前缀为空，索引为 −1，不能将其视作 Python 的末尾元素。
- 完整配对均保留后由 [seal.py](seal.py) 写入 `sealed_predictions.json`。同机以 [extend.py](extend.py) 的 run 子命令作预注册延续，其输出为 `extend.zip`。取回后以 seal 子命令写入 `extend_seal.json`。在线求解进程不读取评分包。[pack_offline.py](pack_offline.py) 封存后装配独立的 `offline.zip`，它只用于离线重算。已具备 `final.zip`、`extend.zip` 和评分包时，在独立目录解压即可运行 [analyse.py](analyse.py)。
- 结果目录 `evidence/` 中 `timing.csv`、`stages.csv`、`active_steps.csv` 和 `trajectory.csv` 支撑停止诊断。`metrics.csv` 支撑全部逐件预算端点。`ranks.csv` 和 `singular_values.npz` 记录参考切线的谱。`paired.csv` 和 `solver_pairs.csv` 分别比较两臂相对母法、固定轮廓后改变求解器。
- [tables.py](tables.py) 从分数表生成 [完整表格](TABLES_ZH.md)，第七节列出高对比每件的各预算停止情况。[plot.py](plot.py) 据已封存材料和轨迹生成矢量相图、离散收敛盆、正交切面、体积图与计时图。仅在离线目录允许读取参考体积。

## 结果解释

强散射测量和母六件的拓扑存在重叠，不能把所有行视作独立物体。三档初值是离散点，未抽样的连续参数区域没有测量支持。12³ 的小原状态残差只能证明离散方程已解到规定精度。峰值 9 的两件上游案例已有明显的网格差，无法据同网格配对直接主张连续体误差。原预算结束的端点可以未收敛，必须同时引用停止记录。

## 中断与恢复

首台 T4 于本地时间 19:13 开始，在 20:28 的最后一次正常日志中有 55 份已完成。20:32 再取日志时运行时已不可达。此前备份 `partial42.zip` 覆盖 42 份，保留 `interrupted_session_1.log`、[分臂计时](evidence/interrupted_timing.csv)和[分组用时](evidence/interrupted_pairs.csv)。已完成的 18 个主配对耗时合计 4347.170 s，另有 1 个初值分臂在线用时 128.549 s，未完成部分无法准确计费。每臂时钟均含共享延拓，不应再与分组用时直接相加。

第二台 T4 在 20:33 从空目录重放。20:55:52 后存储端点不可达，运行时已回收。12 个常规条件 36 份轨迹、两套待续算的首锚已按件保存于 `p1v2d_interrupted/`。其中 10 个三臂均已正停的完整条件原样计入正式结果，实付合计 826.835 s。80 dB 偏心核壳和双立方体的根号 TRF 尚需同机续算，这两个组不能直接保留。整组三臂共 6 份的 454.378 s 单独列为重算开销。[第二台机器分臂记录](evidence/recovery_timing.csv) · [分组用时](evidence/recovery_pairs.csv)

第三台 T4 从 20:57:40 起用 [grouped.py](grouped.py) 依次完成须同机续算的两个常规条件及两档高对比核壳，共 12 个主轨迹和 6 个增量轨迹。21:36:12 后运行时又不可用。空心体峰值 6 此时只有两个原臂回传，计时合计 341.604 s，保存在 `p1v2e_interrupted/`。这两臂都不进入正式结果，且这一合计中共用前缀按臂重复计入。[第三台机器分臂记录](evidence/regroup_timing.csv) · [分组用时](evidence/regroup_pairs.csv)

第四台高内存 T4 自 21:37:52 以完整前台任务按组重放空心体和双球各两档，运行时同步回传已完成文件。四个附加起点条件在另一块 T4 上执行。初值比较跨实例，主时钟比较一律同条件、同硬件、同起点、同一实付前缀。各次中断及重放之间未读取材料真值或留出测量。中断开销另列，不作为任何方法的重建时钟。

## 时钟更正记录

原读出脚本遍历的是预算键名而非秒数，导致错误的短预算索引。签封前保留 `budget_v0/` 与 `legal_original.zip`，按 [重放程序](replay_clocks.py) 读取原先完成的材料、时戳及合法输入，补齐数值截止点的复波。勘误不重新优化或调整任何材料。使用已更正的 `predictions/` 配合原 `extend/` 签封，不能将装有旧索引的在线整包直接用作评分输入。

## 最终回收与复算路径

第四台 T4 回收到 12 个主轨迹和 8 条同机延续，另一台 T4 完成 8 个附加初值臂。两种启动方式的文件层级相同。统一启动会生成 final.zip 和 extend.zip，实际按组回收的归档直接保存相对路径下 `predictions/` 和 `extend/` 中的数组。发布包以这些独立文件为准，包含两份签封。不要把第一台的部分件或后续中断件解压到正式结果目录。

新加坡时间 22:23:06 签封 62 份材料路径和波预测。22:25:43 签封 14 份续算。前者有 102 个不同的材料读出，共 111.369 s，含勘误追加的 43.716 s。后者的 14 个波读出耗时 25.880 s。共 186 个原预算计分端点、54 个延续试验计分端点，均有合规材料。完整配对与独立复核见[研究报告](REPORT_ZH.md)、[逐层附表](TABLES_ZH.md)和[240 行复核收据](evidence/independent_replay.json)。

发布版在线环境独立使用 legal.zip。复算已存分数时，需在完整仓库副本装配[原评分资料](README_ZH.md)，直接运行 pack_offline.py --include-predictions。在独立离线目录运行 analyse.py 后可接着执行 [chords.py](chords.py) 生成 [432 行事后方向分解](evidence/chords.csv)，由同一程序重新形成真锚投影。该分解不产生新答案。独立复算脚本为上一级的 [verify_highres.py](../verify_highres.py)。在线归档不含材料和未用波参考。
