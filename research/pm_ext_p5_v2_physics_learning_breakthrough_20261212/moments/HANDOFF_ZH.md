# 第七轮复算和交接

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [逐件表](TABLES_ZH.md) · [原计划](PLAN_ZH.md) · [选步](SELECTION_ZH.md) · [诊断冻结](ALARM_ZH.md) · [第七轮数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-moments-20261213) · [清单](evidence/package.csv)

在[现有项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging)的独立副本复演。把[第六轮交接](../trajectory/HANDOFF_ZH.md)所列的六份归档及本轮增量包按原目录结构展开到同一根目录。[依赖](../requirements.txt)以单线程为准。重跑长预算母法需支持 least_squares 回调的 SciPy。训练实际使用 Python 3.13.18、PyTorch 2.14.1+cu130、CUDA 13 和 T4。三维场与卷积计算使用 CUDA。训练、轨迹、验证与各次正式运行的数值精度和硬件可从机器记录核对。中文绘图需中文字体，网页构建需 Python Markdown。

## 先用归档数据重算

下面从项目根目录执行。已有数据的选择与封存复核保留原始时间。封存是程序执行顺序及数组一致性记录，不提供防篡改保证。独立复算按观测逐项重算内外区、复波、校准和核腔。归档不含 Institut Fresnel 的实测原件，读取 TP 原件还需沿用[实物交接](../fresnel_moments/HANDOFF_ZH.md)所列路径和权利条件。

```bash
set -e
name=pm_ext_p5_v2_physics_learning_breakthrough_20261212
U=research/$name
J=.artifacts/$name
R=$U/moments
A=$J/moments
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python "$R/selection.py"
python "$R/secants.py" review
python "$R/precision.py" review
python "$R/seal_batch.py"
python "$R/evaluate.py"
python "$R/review_open.py"
python "$R/derive.py"
python "$R/repeat.py"
python "$R/degrees.py"
python "$R/sensitivity.py"
python "$R/tables.py"
python "$R/gallery.py"
python "$R/blocks.py"
python "$R/figures.py"
python "$R/plot_modes.py"
python "$R/plot_precision.py"
python "$R/scene_training.py"
python "$R/review_cavity.py"
python "$R/review_tp.py"
python "$R/tp_shape.py"
python "$R/review_moments.py"
python "$R/tp_angles.py"
python "$U/build_site.py"
```

[块内方向](blocks.html)、[复数逐码查看](gallery.html)与[旋转三轴图](frontier.html)内置绘图数组。数值精度以各个 npz 为准，显示不参与评分。独立复核分别见[开域](evidence/open_review.csv)、[闭腔](evidence/cavity_review.csv)、[实物波形](evidence/tp_review.csv)及[逐次投影](evidence/tp_projection.csv)。

如只核对公开的数表和图，不需要下载任何数值包。重算开域的条件与指标需本轮 [清单](evidence/package.csv) 列出的增量包、第六轮旧 A 数组、前轮数据区、训练记录和母组归档。两组部署的分工按下表执行。每份正式预测文件中的 input 是参考面经实际前端和统一舍入后的带内波，end_fit 是模型对它的预测。end_h1 和 end_h2 从该文件内同一 end_material 生成。base_material 是两步提升后的材料，V 对应三步。lev 为八个列方向，directions 是 n−v 与 d 的两行，end_plain 与 end_weak 是 4.60 GHz 的 240 个复微分。日志内的时间字段均为秒。V 和 C 省略新诊断。

[开发区](evidence/validation.csv)里 source 为 V 的参考行借用 0 号索引和第一条记录槽位，用 physical_steps 保存真实的两步。开发两种权重只共享前八步，累计墙钟含上一个权重的执行，严禁拿它替代独立进程的正式费用。所有开发与训练脚本都不使用两套六件、五件压力或 Fresnel 的目标标签。

## 从独立训练材料重放

重新求解请在新的副本中展开至第六轮，保留第七轮源码和新组观测，使用空的 .artifacts 下本轮 moments 目录。将已发表的本轮 lock.json、seal.json、parent_seal.json 放在归档副本中。新副本由 selection.py 和 seal_batch.py 新建对应记录。开发包只接受 0 至 14 的合法带内观测。正式求解的文件白名单只含通用物理、固定权重、公共名义装置和本臂的 y、sigma。在线程序没有读取材料标签或 H1/H2 的代码路径。[开域观测 ID](../evidence/inputs.csv) · [训练集](../data/DESIGN_ZH.md) · [新材料设计与脚本](../moment_panel/DESIGN_ZH.md) · [新观测 ID](../moment_panel/observations.csv)

[replay.py](replay.py) 可在有 CUDA 的设备执行分段复算。V 依赖第六轮冻结权重，选择程序使用其公开的开发表。复用上面的路径变量，stage 为有足够空间的临时目录。每步将白名单打包并解到独立新目录，再单独调用数值程序。更强的隔离可用下一节的独立机器传输。独立计时只对同一机器的配对比较有效。两批生成后必须汇合到同一套 200 件轨迹，原六件主臂与 M 需串行使用同一台 L4。

```bash
stage=$A/work
mkdir -p "$A/logs"
python "$R/replay.py" leftfit "$stage"
python "$R/replay.py" rightfit "$stage"
python "$R/replay.py" fitnet "$stage"
python "$R/replay.py" develop "$stage"
python "$R/selection.py"
python "$R/replay.py" parent "$stage"
python "$R/replay.py" mainpanel "$stage"
python "$R/replay.py" momenttest "$stage"
python "$R/replay.py" pressure "$stage"
python "$R/seal_batch.py"
```

再从 evaluate.py 起执行上一节。它在读入盲波前执行 [ambiguity.py](ambiguity.py)，记录几组预测是否可能同时合格。训练输入检查 [pairs.py](pairs.py) 只读训练材料与对应的 x、h、v 和八个分辨率值，最终再按相同种子和索引核验。[learn.py](learn.py) 对两个模型采用完全相同的批次、初值和轴置换。训练材料的带内测量来自先前独立 24³ 全波，不生成虚构残差。试探和先验均为确定性冻结算子的产物。训练区内上游和本轮网络共享这些对象，本研究不主张跨拟合。15 折仅重新选择日程。所有旧组和本轮正式组在评分后均视为曝光。

## 按云端实际分工复算

实际在管理机执行 packet.py make，经 Colab CLI 传输到任务专属实例。下方以开发批为例。第一行和末两行在管理机执行。中间一行在只展开 dev-input.zip 的新目录执行。把结果包和日志取回，再开始下一步。包名和处理队列由设备管理方选择，敏感的运行时配置和授权不进入源码或数值归档。

```bash
python "$R/packet.py" make dev dev-input.zip
python -Bu "$R/execute.py" dev cuda 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 results.zip >develop.log
python "$R/packet.py" receive dev results.zip
python "$R/selection.py"
```

|日志名|设备|包类型|参数索引|返回内容|
|---|---|---|---|---|
|leftfit|T4|fit|0 到 79|80 件训练的 x、h、v、分辨率和审计|
|rightfit|L4|fit|80 到 199|其余 120 件|
|fitnet|T4|learn|0|两份权重、损失、计时|
|develop|T4|dev|0 到 14|30 份轨迹，90 个开发前缀|
|parent|L4|独立母法包|按固定次序|两档 12 条长轨迹，各保留快慢两个端点|
|mainpanel|同一 L4|old|0 到 5|A、C、V、X、CAL、RAW 各 12 件次|
|momenttest|T4|moment|0 到 5|A、C、V、X 各 12 件次|
|pressure|T4|stress|0 到 4|五件 εᵣ=9 压力|

索引参数实际为逗号分隔的整数。每个日志保存到本轮数值目录的 logs 下同名 .log。母法使用单独的白名单与前轮数值程序，参见[母法同机规则](../denoise/parent_gpu/PLAN_ZH.md)。

```bash
python "$R/packet_parent.py" make parent-input.zip
python -Bu "$U/denoise/parent_gpu/execute.py" >parent.log
python "$R/packet_parent.py" receive results.zip
```

正式批按独立进程从头读入，不共用目标状态。训练两卡的运行时间按设备秒相加，墙钟重叠不重复算成实际等待时间。

## 开发区的独立前向复核

路线锁定后另在 Colab CPU 上核对五个开发终点的 4.60 GHz 切线。`secants.py` 的 pack 由管理机执行，只传第 0 至 4 件的最终材料、过滤方向、切线读出、名义负载和通用算子。设已取回 dev 数据，且按本次日程 λ=0.5、末段三步。

```bash
python "$R/secants.py" pack dev-secants.zip
```

只将上一步输入包展开在独立工作目录，在该目录以原仓库相对路径执行下行。日志和结果保存后取回管理机的本轮数值目录，保留文件名 secants.npz、secants.csv 和 secants.log。从管理机执行上文 review 即可和 GPU 数值复核。

```bash
python -Bu "$R/secants.py" compute >secants.log
```

这项事后检验不进入训练、验证选步、正式 A 时钟及其摊销。独立成本和数值差见[逐项核对](evidence/secants.csv)。

在同一五件开发材料上还独立重算复双精度剩余量。管理机执行下列第一行。将输入包展开到新的 CUDA 目录后执行第二行，把 tight.npz、tight.csv、tight.log 取回本轮数值目录。最后一行在管理机复核。

```bash
python "$R/precision.py" pack dev-tight.zip
python -Bu "$R/precision.py" compute >tight.log
python "$R/precision.py" review
```

两次立方格林模板的原始系数相同，检验的是给定离散算子下可达到的数值精度。涉及 5 个原点、30 个无源微扰材料和每个终点的 240 个独立上三角位置。参见[高精度表](evidence/tight.csv)。

## 实物和闭腔

[实物交接](../fresnel_moments/HANDOFF_ZH.md)给出两台独立 CPU 的正逆序、210 秒写盘与三频 TP 复核。[闭腔交接](../cavity_moments/HANDOFF_ZH.md)给出两套几何、四个配对方法、负载和裸阵封存。实物与闭腔模型只依赖各自合法输入。实验使用不同物理算子和先验，不能将它们当作一个权重集跨边界条件的独立外测。

维护者按 [package_round.py](package_round.py) 白名单打包。用 registry.py 和项目根目录更新实验手册，两处只追加本轮族及算子，旧观测编号、旧结果和原始求解器保持不变。
