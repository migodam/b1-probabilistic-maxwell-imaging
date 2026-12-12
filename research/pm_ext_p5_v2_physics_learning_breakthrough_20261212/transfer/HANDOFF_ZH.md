# 第八轮复算与交接

[本轮报告](REPORT_ZH.md) · [证明](THEORY_ZH.md) · [逐件表](TABLES_ZH.md) · [原始主张](CLAIM_ZH.md) · [冻结方案](PLAN_ZH.md) · [离线读出规则](DIAGNOSTIC_ZH.md) · [数值文件清单](evidence/package.csv) · [增量数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-transfer-20261213)

## 1　从保存的数组核对

使用[既有项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging)的独立副本。从[第六轮交接](../trajectory/HANDOFF_ZH.md)追溯前六份数值归档，连同本轮增量包按原相对路径解到同一项目根目录。第七轮的告警公式沿用，开域网络及求解不依赖第七轮学习权重。另看[实物的历史依赖和原测量权利](../fresnel_transfer/HANDOFF_ZH.md)和[闭腔的外部输入](../cavity_transfer/EXTERNAL_INPUTS.csv)。实测原始文件和云端凭据都不在发布包。

下列命令从项目根执行。全波和网络使用 CUDA 的部分见第 3 节。已归档的预测和评分可在 CPU 上核对。参照[软件依赖](../requirements.txt)，需要支持 least_squares 回调的 SciPy 才能重算母法。实际训练使用 Python 3.13.18、PyTorch 2.14.1+cu130、CUDA 13、T4。中文图件需华文黑体或 Noto Sans CJK SC 等中文字库。建议把原始发表副本置于另一目录，复核程序会改写工作副本内的派生表和图。

```bash
set -e
name=pm_ext_p5_v2_physics_learning_breakthrough_20261212
U=research/$name
J=.artifacts/$name
R=$U/transfer
A=$J/transfer
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python "$R/verify_training.py"
python "$R/selection.py"
python "$R/seal_batch.py"
python "$R/ambiguity.py"
python "$R/offline_packet.py" review forecast
python "$R/offline_packet.py" review project
for t in evaluate review_open derive repeat alerts propagate prefixes wave_change representation held_noise tables gallery figures
do
  python "$R/$t.py"
done
python "$R/review_cavity.py"
python "$R/tp_material.py"
python "$U/fresnel_transfer/recheck.py"
```

有原始两个 TP 文件的研究者还可以执行下面三步。第一步从文本解析复数频率、源和接收方向，对主预测逐键独立复算。第二步将归一误差分成与预测向量正交的分量和复比例误差，仅分析，绝不将复比例回写。第三步按源方向和频率分解，检验去掉任一方向或任一频率是否会翻转排序。上述两种分解均为评分后的辅助解释。共同序号对每件取所有方法、两次实例均已受理的最大公共序号。

```bash
python "$R/review_tp.py"
python "$R/tp_shape.py"
python "$R/tp_angles.py"
```

原始实测文件受限时，可用 [Fresnel 交接](../fresnel_transfer/HANDOFF_ZH.md)的标准库复核和已经发布的逐频结果。不能据此声称重新读取过实测原波。

## 2　先判断哪一层可能出错

| 要查的物理量 | 保存位置与核对方法 |
|---|---|
| 训练信息与新增成本 | [轨迹](evidence/trajectories.csv)、[矩阵核对](evidence/metric.csv)、[独立探针](evidence/training_audit.json)、[训练](evidence/training.json)、[损失](evidence/loss.csv)。探针存于 `learn/checks.npz`，不必存下成百套稠密矩阵。完整矩阵由 [metric.py](metric.py) 重建。 |
| 步数与数据边界 | [15 件开发表](evidence/validation.csv)、[比较](evidence/selection.csv)、[逐件留一](evidence/folds.csv)、[正式选择](evidence/lock.json)。先检查开发选步是否一致，再看正式成绩。 |
| 解封顺序 | [149 条预测](evidence/seal.json)、[母法双检查点](evidence/parent_seal.json)、[附加预测](evidence/suggestion_seal.json)。封存指写完、核对后才允许读目标，不提供密码学防篡改证明。 |
| 实际存档 | 数值包中 `results/组名/组名编号_档位_方法.npz` 及同名 JSON。例为 `results/old/old01_70_A.npz`。`coarse_history` 是粗格展开，`block_history` 是分块提升，`last_history` 的 0 是自由精修起点，2 是第二步之后的当前受理态。`frozen`、`proposal`、`learned`、`anchor` 分别为 h、v、网络建议、第一次锚点。`end_material` 是正式 24³ 结果，`end_x` 是 12³ 块平均。 |
| 波与物理约束 | [逐步审核](evidence/descent.csv)、[原始计时](evidence/jobs.csv)、[前端与共同输入](evidence/front.csv)、[原波与图像](evidence/scores.csv)、[压力组](evidence/pressure.csv)。H1 有 768 个复分量，H2 有 240 个上三角复分量。实虚分别按对应档噪声标准差归一。 |
| 机制核对 | [原始建议](evidence/suggestions.csv)、[两档配对](evidence/suggestion_by_object.csv)、[删一件](evidence/suggestion_contrasts.csv)、[第二步读出](evidence/prefixes.csv)、[复波差的逐码方向](wave_change.html)、[表示极限](evidence/mass_limits.csv)、[步数分解](evidence/prefixes_summary.csv)。末表把误差差异拆成相同步数的差、额外一步的变化及 V 的重放差。IoU 取负号，所有负差均利于 A。 |
| 留出读数的条件不确定性 | [单档](evidence/held_repeat.csv)、[同一热噪声下的胜率](evidence/held_rank.csv)、[两档相关胜率](evidence/held_joint.csv) |
| 费用与母法 | [固定费用](evidence/cost.json)、[部署分项](evidence/runtime.csv)、[母法](evidence/parent_cost.csv)。训练、装置预计算、开发和独立复算都不能混入单次在线神经推理。各对照的实际运行另外保留。 |

## 3　从训练轨迹重新求解

本节另用空白复演目录。在新副本展开前六轮依赖、本轮 `transfer_panel` 数据和全部源文件，保留 [选择规则](PLAN_ZH.md)。使用空的 `.artifacts/…/transfer`，不要展开已完成的本轮开域预测。先把本轮源码旁的 `evidence` 移到复演副本之外保存，另建空的 `evidence` 目录，使选择、封存、复算都只读取新生成的记录。下方复用第一节的环境变量。

[造波与隔离](../data/DESIGN_ZH.md)对训练标签和开发标签分别授权。[配对组装](pairs.py)只取 200 件训练体和第六轮相应 x、h、v，三种训练均初始化为 `trajectory/learn/full.pt`。要从材料库开始，先按[第六轮](../trajectory/HANDOFF_ZH.md)生成这些轨迹与权重。没有读取新旧正式组或实物标签的入口。开发、正式测量只传同档 y、标准差与公共名义设计，合法权重独立携带。[原观测](../evidence/inputs.csv) · [新增材料](../transfer_panel/DESIGN_ZH.md) · [新增观测](../transfer_panel/observations.csv)

```bash
stage=$A/work
mkdir -p "$A/logs" "$R/evidence"
python "$R/replay.py" learning "$stage"
python "$R/verify_training.py"
python "$R/replay.py" develop "$stage"
python "$R/selection.py"
python "$R/replay.py" parent "$stage"
python "$R/replay.py" mainpanel "$stage"
python "$R/replay.py" transtest "$stage"
python "$R/replay.py" pressure "$stage"
python "$R/seal_batch.py"
python "$R/ambiguity.py"
python "$R/diag_run.py" forecast "$stage"
python "$R/diag_run.py" project "$stage"
```

两次 `diag_run.py` 使用独立新目录。第一次只含已冻结建议、两步体和名义装置，第二次在前者存档后才能使用真值。最后执行第一节 `for t` 循环。若只复演开域，停在该循环之后即可。[闭腔复演](../cavity_transfer/HANDOFF_ZH.md)和[暗室复演](../fresnel_transfer/HANDOFF_ZH.md)各有独立脚本和 210 秒资格规则。

**实际设备分工。** 训练、开发、新组、越界压力用 T4。原组与长预算母法在同一台 L4 串行运行，封存时核对这两种硬件。若只有一台设备，可在独立副本另行记录实际设备和计时协议，不能把旧时间或原封存结论移用过来。建议通过下节分包令管理机只承担任务调度和核对。绝对时间与不同机器上的末位舍入不保证重复。

## 4　不同机器之间只传本阶段所需输入

[replay.py](replay.py) 会将每个阶段展开到独立新目录。实际运行时用相同白名单在管理机组包，再将包单独移到 Colab 对应工作目录，执行下列等价命令。云端只需本阶段解包后的文件和依赖。以开发批为例，第一行在管理机，第二行在已展开的设备目录，余下命令在取回结果的管理机。

```bash
python "$R/packet.py" make dev dev-input.zip
python -Bu "$R/execute.py" dev cuda 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 results.zip >develop.log
python "$R/packet.py" receive dev results.zip
cp develop.log "$A/logs/develop.log"
```

| 阶段标签 | 组名 | 传给 execute.py 的编号 | 每次接收后保留的文件 |
|---|---|---|---|
| learning | learn | 0 | 三套权重、训练成本、损失、矩阵统计及探针共 7 项 |
| develop | dev | 0 到 14，逗号分隔 | 15 对状态和日志 |
| mainpanel | old | 0,1,2,3,4,5 | 84 对 |
| transtest | trans | 0,1,2,3,4,5 | 60 对 |
| pressure | stress | 0,1,2,3,4 | 5 对 |

母法用 [packet_parent.py](packet_parent.py) 的 `make 文件名` 和 `receive 文件名`，设备端用 `python -Bu "$U/denoise/parent_gpu/execute.py" >parent.log`，取回 `results.zip` 和 `parent.log`。附加读出按 [diag_run.py](diag_run.py) 使用 [offline_packet.py](offline_packet.py) 与 [offline_kernel.py](offline_kernel.py)。各阶段日志取回后写入 `$A/logs/阶段标签.log`。所有实验齐全时，[package_round.py](package_round.py) 按封存相对路径和子任务清单重建增量包。无法从指标表恢复原始复波或重新认定一项新的独立盲测。

### 一次计算中断如何入账

12 月 13 日首次 L4 上的长程母法已经完整回传，12 次独立进程的墙时合计 674.034 秒，CPU 合计 670.570 秒。之后原组在 03:45:04 提交，04:07:06 的[最后进度](evidence/interruption.csv)为 83/84。1322 秒为提交至最后一次有效观测的间隔，含上传和查询等待，无从还原精确设备用时。此后服务列表中不再有该会话，未收到可供核验的原组数组。中断原因不明。此处的 83 次只计为已观测进度，未作评分。保留已取回的首次母法轨迹于增量包的 `transfer/parent_interrupted/` 和 `transfer/logs/initial_parent.log`，不参与任何排名。

重跑沿用先前选定的权重、受理顺序和步数，在另一台 L4 上连续完成原组和母法，分批回传。所有正式比较均用这次重跑。生成独立副本时直接做一次完整配对即可，重建归档时若不存在首次中断目录会跳过这部分历史文件。其余训练、新组、压力组和实物均保持原始收回版本。

### 离线复算期间的两处程序勘误

第一次运行建议统计时少传材料索引，补全后发现把全部 216 份独立预测的数量套用到了 96 份原始建议上。已在 [propagate.py](propagate.py) 显式检查材料索引、量化后的合法输入、24 组各四种原始建议及其与 120 份两步读出的分区。修正后从这一步接续，不重新求解、不改变封存、超参或评分。另列 [逐阶段表](evidence/stages.csv) 和 [逐件表](evidence/stages_by_object.csv)。独立复核覆盖 168 个原组或新组端点，五件压力另由评分和波残差程序处理。

## 5　下一次研究从哪里开始

既有六件、各轮新增组、压力组、闭腔及两个 Fresnel 物体均有曝光记录，不再用作后续训练或超参数选择。首次确认须另取新材料或实物。新实验应保留 C、X、L、V 与同机长预算母法，实物还要保留同架构去掉相干项的 N 和非神经 D。若改变分割空间，继续并列报告原始 12³ 复制合同，不能以 24³ 的结果代签。
