# 第五轮复算和交接

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [逐件表](TABLES_ZH.md) · [开域约定](PLAN_ZH.md) · [开发规则](SELECTION_ZH.md) · [数值勘误](CORRECTION_ZH.md) · [删点协议](ALARM_ZH.md) · [数值附件](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-localfield-20261213) · [逐文件清单](evidence/package.csv)

## 使用已有数值

从[原研究仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging)的独立副本运行。把[第四轮交接](../denoise/HANDOFF_ZH.md)列出的前四份附件及本轮增量附件按原目录结构展开到同一根目录。前三份和第四份提供训练、开发、原观测、旧对照和三个冻结网络。本轮不再训练。环境沿用[项目依赖](../requirements.txt)。重跑长预算原法需支持 least_squares 回调的 SciPy，现场用 1.16.3。三维图需要支持中文的字体。各机器的版本见[逐次计费](evidence/jobs.csv)和附件中的 execution.json。全部时钟取单机实际记录，不能跨设备假定速度相同。

以下路径在项目根下，先用保存结果复算。顺序核验会保留已经存在的封存时刻。开域在线包不包含测试几何、评分器、仿真留出波和新组的替代材料。封存是流程内的顺序和完整性检查，无法防止事后改写所有文件。

```bash
set -e
name=pm_ext_p5_v2_physics_learning_breakthrough_20261212
U=research/$name
J=.artifacts/$name
R=$U/localfield
A=$J/localfield
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$R/selection.py"
python "$R/seal_batch.py"
python "$R/witness.py" seal
python "$R/evaluate.py"
python "$R/review_open.py"
python "$R/witness.py" score
python "$R/account.py"
python "$R/tables.py"
python "$R/gallery.py"
python "$R/figures.py"
python "$R/precision.py"
python "$R/separation.py"
python "$U/fresnel_localfield/recheck.py"
python "$U/build_site.py"
```

[开域独立复核](evidence/open_review.csv)使用完全独立的数组读出和评分实现。以下两个分支的独立核算需要额外的原始数据。闭腔参照[闭腔外部数据](../cavity_localfield/EXTERNAL_INPUTS.csv)，Fresnel 原始 TP 依照[实物数据入口](../fresnel_localfield/HANDOFF_ZH.md)准备。原文件未重新分发。第一条独立读 48 份材料和盲波，第二条用两个原始测量文件的物理读数键逐个复算 12 份主判据。无需重跑反演即可核对[闭腔复核表](evidence/cavity_review.csv)与[实物复核表](evidence/tp_review.csv)。

```bash
python "$R/review_cavity.py"
python "$R/review_tp.py"
```

## 重新做盲反演

请另用空的结果目录和证据目录。以下接收程序只补缺件，旧结果和原始封存单保留在原副本。手头的材料都已曝光，重放只能确认实现，无法获得新的首次盲测。重做首次确认需要独立几何和事前选择。原组、越界组与实物均沿用原数据 ID，见[原开域](../evidence/inputs.csv)、[新开域](../seam_panel/observations.csv)、[闭腔](../cavity_localfield/observations.csv)和[总登记](../../experiment_handbook/OBSERVATIONS.csv)。开域装置沿用 Zheng Huijie 的 V8，原稿在研究工作区 research/port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md。复算所需的[开域装置](../../port_maxwell_highres_3d_benchmark_20261211/physics.py)和[端口合同](../../port_maxwell_highres_3d_benchmark_20261211/contract.py)已随研究仓库提供。实物数据源为 Institut Fresnel。Astra 负责主张、开域对照、盲判与裁决。Sol 实现新组造波和离线反事实审计、两台 CPU 实物反序重放及闭腔独立确认。

先在离线根目录造开发包与母法包。每个包转移到独立的空目录，解压后在该目录中运行对应命令。各端均按上文定义 U、R 等相对路径。输出 zip 与日志分别带回离线目录。开发包已按原运行用首次稀疏实现。正式开域主组与母法须在同一 L4 上串行。原母法没有访问网络权重，沿用原精度，快检查点 M40 与长预算 M 共用原轨迹。具体开销见[同机合同](../denoise/parent_gpu/PLAN_ZH.md)。

```bash
# 离线
mkdir -p "$A/logs" "$R/evidence"
python "$R/packet.py" make dev dev-input.zip
python "$R/packet_parent.py" make parent-input.zip

# T4 上的开发包
python -Bu "$R/execute.py" dev cuda 0,1,2,3,5,7,9 dev.zip >fielddev.log

# L4 上的母法包，输出 results.zip，带回时命名为 parent.zip
python -Bu "$U/denoise/parent_gpu/execute.py" >parent.log

# 离线，按 7 个独立物体重建日程选择
python "$R/packet.py" receive dev dev.zip
python "$R/selection.py"
python "$R/packet_parent.py" receive parent.zip
for group in old stress seam; do
    python "$R/packet.py" make "$group" "$group-input.zip"
done
```

本轮开发锁定 b=3、t=1，见[选择单](evidence/lock.json)及[真实留一](evidence/folds.csv)。如重跑开发得出不同选择，另记为新试验。只复演正式反演时可以直接保留原开发记录、日志和选择单。每个正式包均独立解压，无前次 BPS 与装置缓存。seam-input.zip 解压两次。要复演原稀疏乘路径，第一次在该包内用同目录源码的 [fast_atomic.py](fast_atomic.py) 替换 fast.py，第二次保持原包。不要改动其他包。

```bash
# L4 长预算返回后，同一实例全五臂
python -Bu "$R/execute.py" old cuda 0,1,2,3,4,5 old.zip >mainpanel.log
# 同一 T4 上首次稀疏乘、固定顺序重放、越界五件
python -Bu "$R/execute.py" seam cuda 0,1,2,3,4,5 first.zip >seamtest.log
python -Bu "$R/execute.py" seam cuda 0,1,2,3,4,5 seam.zip >seamfixed.log
python -Bu "$R/execute.py" stress cuda 0,1,2,3,4 stress.zip >stresscase.log

# 离线，首次结果另存，确认目标目录尚不存在
python "$R/packet.py" receive seam first.zip
test ! -e "$A/atomic"
mv "$A/results/seam" "$A/atomic"
for group in old seam stress; do
    python "$R/packet.py" receive "$group" "$group.zip"
done
cp fielddev.log parent.log mainpanel.log seamtest.log seamfixed.log stresscase.log "$A/logs/"
python "$R/seal_batch.py"
python "$R/probe_packet.py" make seam dropseam-input.zip
python "$R/probe_packet.py" make old dropold-input.zip
```

删点诊断只用 24³ 的 A 预测体、噪声标度与设计。两个包各在新的空目录里解压，在另一个 L4 上串行使用下列两条命令，各产生 results.zip，带回时分别命名为 dropseam.zip 和 dropold.zip。第一次尝试在存档时遇到字段 path 与写文件参数同名，没有成功写出任何案例。改用 history 后在同一实例完整复演。失败尝试缺少独立耗时，未并入完成批次的耗时统计。

```bash
# 两个独立目录
python -Bu "$R/probe_wave.py" >dropseam.log
python -Bu "$R/probe_wave.py" >dropold.log
# 离线
python "$R/probe_packet.py" receive seam dropseam.zip
python "$R/probe_packet.py" receive old dropold.zip
cp dropseam.log dropold.log "$A/logs/"
python "$R/witness.py" seal
```

然后从第一节 evaluate.py 继续，至此才能加载原物和隐藏波。另按[造波依据](../seam_panel/DESIGN_ZH.md)、[原装配反事实](../seam_audit/HANDOFF_ZH.md)、[闭腔](../cavity_localfield/HANDOFF_ZH.md)及[交叉极化](../fresnel_localfield/HANDOFF_ZH.md)复算分支。数值附件由 [package_round.py](package_round.py) 按封存单和四个分支的清单建立，只取数值与公开日志，排除凭据和测量原文件。

### 双精度数值复核

这一步在删点体也锁定且评分后另外执行，不会影响任何材料选择。两种固定假设的原始输入都来自上述 24 份记录。[假设](DOUBLE_ZH.md) · [结果](evidence/precision.csv) · [按频率核验](evidence/precision_fields.csv)

```bash
# 离线。old 在此只表示同一总包，包内会出现两组共 24 份材料对
python "$R/double_packet.py" make old double-input.zip
# 独立 T4 空目录中解包，在该目录中执行，返回 results.zip 与日志
python -Bu "$R/double_check.py" >coldpair.log
# 离线
python "$R/double_packet.py" receive old results.zip
cp coldpair.log "$A/logs/"
python "$R/precision.py"
python "$R/separation.py"
```

若只从附件复核，直接使用最后两条命令。分支齐备后，可用下列命令按 861 个存档文件的白名单重打增量附件，生成静态网页。

```bash
python "$R/package_round.py"
python "$U/build_site.py"
```

## 读数和成本

- [主封存](evidence/seal.json)列出正式及首次运行，另有[长程母法](evidence/parent_seal.json)和[删点检查](evidence/witness_seal.json)。如 old01_80_A.npz，input 是馈给算法的复数输入，coarse_history 是起点与 6 次展开，block_history 是守恒的三个试探前后的粗格参数，base_material 为对应受理的细体，anchor 为冻结引导。last_history 终态、u1_material 与 u1_x 分别是细格轨迹终点、完整材料与 12³ 均值，u1_fit、u1_h1、u1_h2 分别是全入带及两组盲测的复波。
- [分数](evidence/scores.csv)中 joint4 按母法合同，fine4 按实际细网，strict 与 strict_fine 各加 ≤80 秒、相对 M 至少三倍和核腔不退。[比较](evidence/effects.csv)将每件两档先平均，[逐件差](evidence/by_material.csv)正负均指 A 减对照。原组与新组不能串成十二次同分布抽样。
- [运行时间](evidence/runtime.csv)从读取输入计至两组复波已计算且同步，包括装置查表及网络加载。各阶段的内部耗时不能再次加到阶段总耗时。dispatch_s 另含解释器、初始化和写文件。独立预计算、正式回收、开发成本分列在[批次](evidence/sessions.csv)和[离线明细](evidence/offline.json)。开发、删点行是进程内各例总和，未含会话创建、重试和跨网传输。删点与真实装配补偿都没有参与在线选解。
- [逐码复波](gallery.html)的显示量经过压缩，取数以完整 NPZ 或 CSV 为准。浏览器需支持 DecompressionStream。无交互环境可读[逐件表](TABLES_ZH.md)和[静态图](figures/paired.png)。
