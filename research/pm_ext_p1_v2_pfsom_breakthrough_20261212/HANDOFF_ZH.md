# P1-v2 复现与研究交接

[中文报告](REPORT_ZH.md) · [完整推导](THEORY_ZH.md) · [GitHub 版本与复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p1-v2-pfsom-breakthrough-20261212) · [实验手册](../experiment_handbook/index.html)

## 先读什么

任务从母论文 V8 中文版、[PF-SOM 第一轮](../pm_ext_p1_pfsom_20261212/REPORT_ZH.md)和[第一轮推导](../pm_ext_p1_pfsom_20261212/THEORY_ZH.md)继续。原 V8 中文本位于 research/port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md，PDF 同目录。原文和原始实验均未修改。主问题见[研究主张](ORIGIN_ZH.md)。B 的五轮按[冻结顺序](cavity/DESIGN_ZH.md)阅读，第三轮根号版决定多频和实测的材料惩罚。多频保留同优化器的主比较，第四轮之后加报活动集实现的迁移。额外初值只做原先冻结的双臂。所有选择发生在多频与实测保留波计分之前。

本文中“盲”限于对应求解进程对留出波、材料和真实器件误差的隔离。开发件的公开报告早已可见，不能当作新独立物体。没有训练神经网络、监督选图或把多次迭代当作重复试验。

## 目录与先决输入

固定版本解压到独立的完整项目副本根目录。复算包保留 research/ 和 .artifacts/ 的原相对层级。只读报告、图和逐件 CSV 不需要下载数据。重新求解请用新的输出位置，避免与现有封存文件混用。

* **开闭腔 B** 使用 [原高 Q 夹具](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 的 legal.npz 和 contract.json。条件为 pmpc09_3d_01 至 06，各接 /closed_modal/p4_k20_s70_r2_l1 与 /near/p4_k20_s70_r2_l1。仪器配置、空场及 70 dB 已带噪训练波完全复用。离线评分另需各夹具 sealed.npz 和[真锚及背景锚分解](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-sensitivity-nullspace-20261210)，复算包不重复散发外部目标标签。强基线代码来自 port_maxwell_parasitic_ceiling_break_20261209、port_maxwell_highq_parasitic_20261209、port_maxwell_vvna_strong_controls_20261210 与 port_maxwell_vector_20261206。
* **多频 A** 使用[原四频基准](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211)及同仓 [P2-v2 高对比采集](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-highcontrast-20261212) 的 24³、70 dB 视图。训练包 highres/legal.zip 已含重跑需要的 18 个波视图、标称开关、物理代码和脚本。完整训练 ID 在[清单脚本](highres/pack.py)及归档的 highres/legal/manifest.json。两次签封均适用于实际归档。从头求解时用全新工作目录，按新的设备时钟产生新封存。另需原基准和 .artifacts/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/acquisition 下的独立 vault 才可从原始参考重新评分。P2-v2 中的 shell、hollow、gap 是三种形状，6 与 9 是同形状不同峰值。shell 和 hollow 与原四频几何重叠。压力组只沿用 24³ 参考，未把不同离散当成重复样本。
* **Fresnel C** 使用 [Institut Fresnel 实测交接](../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md)、[V8 审计](../port_maxwell_full_audit_remediation_20261211/D_FRESNEL_ZH.md)和[父轮发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-full-audit-20261211)。同物体 target-01 与 target-03 对应 TwoCubes 和 CubeSpheres。两件的整角划分沿用 [P1](../pm_ext_p1_pfsom_20261212/fresnel/REPRODUCE_ZH.md)。需要父轮准备好的 iop_processed 训练包、独立标准校准、P1 角度分包及合法取得的独立实测评分文件。本轮发布预测和衍生证据，不打包原始 .exp。

## 复算顺序

在根目录设置以下路径。Python 3.13，NumPy、SciPy、threadpoolctl、Matplotlib。高分辨率需 SciPy 1.16 以上的 least_squares 回调。A 使用 PyTorch CUDA，C 使用 CuPy CUDA。B 复验机为 Colab CPU、Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3。每个求解进程内只给一个 CPU 数值线程。

~~~sh
S=pm_ext_p1_v2_pfsom_breakthrough_20261212
D=research/$S
O=.artifacts/$S
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
~~~

### A　多频与高对比

按照[多频交接](highres/README_ZH.md)和[冻结方案](highres/FREEZE_ZH.md)执行。在线解压 highres/legal.zip 到空目录。装入独立机器的压缩包不含 vault。在在线端运行首条命令，在收回 highres/final.zip 后按项目层级解压并在评分端签封。增补脚本 highres/extend.py 单独复制到同一在线工作目录，保留该机的 prefix/ 缓存，仍仅提供最初的训练包。完成后将另一个归档 highres/extend.zip 取回解压签封。两个签封均完成后方可在评分端打包，在独立离线目录解压 offline.zip 评分。

~~~sh
python -u "$D/highres/run.py" --device cuda --methods dbim root actroot --with-basin --save-prefix --tag final
# 评分端收回 final.zip 后
python -B "$D/highres/seal.py" --methods dbim root actroot
# 原求解机器继续，仅读训练输入、已付首锚和原末材料
python -u "$D/highres/extend.py" run
# 评分端另收回 extend.zip 后
python -B "$D/highres/extend.py" seal
python -B "$D/highres/pack_offline.py" --include-predictions
python -u "$D/highres/analyse.py"
# 仅在评分完成后，复算两种端点位移的弱块和复波分解
python -u "$D/highres/chords.py"
# 下两条在含完整仓库、已取回评分表和相应独立参考的目录执行
python -B "$D/verify_highres.py"
python -B "$D/plot_chords.py"
~~~

增补原因是所有峰值 9 主轨迹均在原 300 秒内先耗尽评价数。全部 18 个主条件统一按原正停止或同机剩余时间处理。详见[同机分段重启](highres/FREEZE_ZH.md)。从已存结果复核时可以跳过两个在线命令和已存在的签封，直接重算离线分数。具备原始评分库时可进一步执行 verify_highres.py，从封存数组复核主表与补时表的材料、留出复数、截止时间与正交分量合计。两份签封共 62 条原轨迹与 14 条延续。chords.py 是评分后的辅助诊断，独立重算参考导数，实测单 CPU 线程 31.85 秒，只输出 432 项标量。复算第 6 节弱块理想校正时，在 metrics.csv 内按组取主初值、full、dbim，逐行以全图相对误差平方减 x_weak_over_truth 后取平方根，再计算中位数。

首台高内存 T4 在完成 55 条、已回存 42 条后会话丢失，未进入评分。其已完成 54 条主轨迹时间约 4,347 秒，另有附加初值的部分消耗。已回存内容单列为 highres/partial42.zip，属于中断记录。新高内存 T4 从原始带噪训练包重新开始全部 62 条，逐组备份。新机运行中不得从旧机借入端点、权重、首四频缓存或墙钟。第二台也在 36 条后消失。保留第二台已回存且不需补时的十个完整配对组。偏心核壳和双立方体的 80 dB 组须补时，连原始三臂整组重算，旧六份单列在 highres/p1v2d_interrupted。第一台中断归档只作失效记录，不可解压到主答卷目录。

**实际断点调度。** 为避免再次丢失未完成条件，之后在空在线目录提供同一份 legal.zip 及 highres/ 下的 extend.py、grouped.py。使用下面的命令逐组运行剩余条件，并把 predictions 和 extend 两个目录下已完成的整个组回收到工作区。每组先运行同一个 run.execute，再用 extend.resume 在同一运行时追加剩余预算。高对比的额外初值仍是两臂。每次按同一输入、初值和设备配齐该组所有方法。全体齐套后按上面两个 seal 命令签封，再开启离线评分。

~~~sh
python -u "$D/highres/grouped.py"
~~~

第三实例上完成两组 80 dB、核壳峰值 6 和 9 的全部原始与补时后，空心体未完整即失去实例。废弃的两个部分端点和日志放在 highres/p1v2e_interrupted。余下的组可在新机器只给出未完成组名。实际将四个主条件与四个额外初值分在两台独立 T4，按如下两行分组。每个条件内的所有方法和补时都在同一运行时串行执行。不同初值之间有设备差异，只检验反演的终点敏感性。

~~~sh
python -u "$D/highres/grouped.py" --groups hollow_e06_70 hollow_e09_70 gap_e06_70 gap_e09_70
python -u "$D/highres/grouped.py" --groups shell_e06_70_init050 shell_e09_70_init050 shell_e06_70_init150 shell_e09_70_init150
~~~


**原计时错误与校正。** 第一次 run.py 用字典键 short、long、full 搜索数值时间，所用 NumPy 把比较转成字符串，三档都选了末点。独立检查时先发现超 48 秒的轨迹索引相同，原 seal.py 用数值时间的检查也会拒绝。首次离线评分前，改正 run.py 和 legal.zip，在每臂已保存的接纳表里按数值时限取最后合法点。37 条轨迹的短档与其中 3 条的长档需追加读出，同一独立 Tesla T4 上用原 estimate 重解，共 43.716 秒，计作留出预测。所有原训练候选、时钟、试算、完整停机点和对应预测保持原样。300 秒补时程序独立按数值计时，未受此问题影响。

使用修复后的 legal.zip 或发布版 predictions 可直接复算。为复原原始差异，另附未修复的 legal_original.zip 和仅含受影响预测包的 budget_v0/，以及补算输入与回传的 clock_jobs.npz、clock_answers.npz。不得把旧文件混入正式评分。若需原样核对自动校正，在独立副本的签封之前将 budget_v0 中 37 项临时放回该副本的 predictions，与其余 25 项组成原始 62 项。执行 highres/replay_clocks.py 的 plan 生成工单，使用已回传答案执行 merge，或在另一个只含 clock_input.zip 解压内容的求解端用同脚本的 run 重新计算答案。校正清单见[逐个读出](highres/evidence/clock_repair.csv)与[运行账目](highres/evidence/clock_receipt.json)。首次封存后校正脚本会拒绝修改任何预测。

预先从同一带噪波单独对 four_cubes_70 做 Colab CPU 计时，首个四频材料共用 10.135 s。原生与同优化器根号版分别 142.843 s、163.574 s。活动集版在同一运行时恢复缓存，仍全额计入前缀，用 82.700 s。三者 48 秒分别进入第一轮 polish、第一轮 polish 和活动集。该项只查预算覆盖范围，不按结果选择下一件。CPU 的三个原始端点保存在 highres/cpu_timing，独立于主表。

### B　五次封存与反证

[逐件证据、验证器和作图](cavity/README.md)中有完整命令。复算包中的 cavity/L1 至 L5 包含原始材料、时序、训练预测与 seal.json，原始波评分可直接从封存结果重做。每轮在线输入由 pack_online.py 构建，运行时只使用 legal 与 contract。离线包要等相应 seal.json 创建后另行准备。B 的线上作业用了两个单线程进程，各自处理一个夹具。L1、L2 的封存后评分用本地单线程，L3 到 L5 用 Colab 的独立评分目录。相同的预测脚本与评分脚本如下。

~~~sh
python -B "$D/cavity/pack_online.py"
for loop in L1 L2 L3 L4 L5
do
    python -u "$D/cavity/run.py" --loop "$loop" --workers 2
done
~~~

切换到离线目录或直接对归档的封存文件执行下列命令。从封存结果开始时跳过上段的在线求解。两点反例只使用合成夹具和人为指定的新介质，不用六件材料标签。

~~~sh
for loop in L1 L2 L3 L4 L5
do
    python -B "$D/cavity/score.py" --loop "$loop" --workers 1
    python -B "$D/cavity/residual.py" "$loop"
done
python -B "$D/cavity/verify_saved.py" --loop L1 L2 L4 L5
python -B "$D/cavity/verify_saved.py" --loop L3 --physics
python -B "$D/cavity/check_methods.py" --loop L1 L2 L3 L4 L5
python -B "$D/cavity/witness.py"
python -B "$D/cavity/identities.py"
python -B "$D/cavity/third_state.py"
python -B "$D/cavity/optimal_code.py"
python -B "$D/cavity/attribution.py"
python -B "$D/figures.py"
python -B "$D/explore.py"
python -B "$D/codebook.py"
~~~

新增的两态与三态材料反例不需 sealed.npz。third_state.py 从均匀对比度 0.45 自建两对码本，依次按合并后 20 码和补足 37 码构造截面。两次结果分别保留。optimal_code.py 对补足覆盖后的两对材料穷举 6,561 个三态组合并作独立最小范数原像校核。有限截面的 Newton 校正有严格的原波绝对容差，在线性代数库不同时可能需要不同的减半次数。因此包内附原始两对及首次合并试验的材料、方向、矩阵与差波数组。只复核判别界可直接从 optimal_code.py 开始。attribution.py 另属离线评分，需各轮 seal.json、L3 与 L5 预测及原母文真锚 full 与 switch 两套微分，复算 82.3% 的去向、六件逐件上界及只许沿新增 16 维修正时的最小可能误差。它只输出标量诊断。

### C　实测

详见[实测复算](fresnel/REPRODUCE_ZH.md)。先在一个独立空目录运行仅含角度训练子集的 H1 专项，封存后再向另一个空目录提供完整 13 频训练包。同一 T4 串行跑，两件交换先后。主实验第一件签封后，小网格的单频算子验证误用了混频列表前 73 个键。原算子拒绝该输入。恢复脚本只让该项验证取同频键，原签封材料及预测不改，第二件沿用原训练合同。主表以 24³ 反演为准，48³ 为细网前向读出。

## 解释结果时须保留的边界

* 用每一数据族自身的频率、噪声、空场与参考网格。弱方向分数不可跨族直接相减，Fresnel 几何代理不能当作实测体素真值。
* 墙钟是每臂可用上限。算法收敛可早停。B 的 45 次合同和 450 次时限复验分列。计时停止后保存超时前缀需要重新生成复波，未给该操作另计在线预算，未用它改变选择。A 的完整停机可能仍未满足收敛判据，以每件停止码为准。
* A、C 的额外保留波预测与评分不参与在线选择。复算时墙钟入选步数可因硬件、库、并发和缓存而变。先用封存轨迹检查原表，再进行同机新跑。
* [复算包脚本](pack.py)只按列明的目录收集资料。主报告图需要中文字体，非 macOS 可通过 CHINESE_FONT 指向本机合法的 CJK 字体。报告网页由 render.py 和 Python-Markdown 生成。

