# 第四轮的复算与交接

**快速复算只使用已经封存的预测和测量。** 若要重跑反演，先按组打出独立在线包。重跑时钟能改变端点，保留本次结果，另建副本复演。真实暗室原始波不随附件分发。

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [开域事前约定](PLAN_ZH.md) · [同卡对照约定](parent_gpu/PLAN_ZH.md) · [数值清单](evidence/package.csv) · [主终点](evidence/scores.csv) · [同机长程](evidence/parent_scores.csv) · [分项时间](evidence/account.json)

## 1　所需材料

使用 [Inv_SLAM 研究仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 四轮代码和 [Python 依赖](../requirements.txt)。完整重算长预算还需支持 least_squares 回调的 SciPy，现场为 1.16.3。官方评分只依赖存档值，不要求重新训练。把下列数值包按各自目录结构展开在同一独立副本根目录。增量包包含 663 项数值与日志。

|序次|来源|用于本次复算的部分|
|---|---|---|
|一|[P5-v2 基础包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212)|原六物、名义装置、长预算结果、训练、开发、越界与粗端网络|
|二|[守恒子格包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212)|子格权重与开发起点、第一次确认六物、首台严格时钟实物输出|
|三|[全域细网包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-overlapping-20261212)|跨块六物和前轮轨迹|
|四|[本轮增量包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-visible-prior-20261212)|双先验、七件开发记录、首次使用的六件开域材料、125 个短程进程、12 个同卡母法进程、闭腔与第二台实物输出|

开域原始设计由 Zheng Huijie 的 Port–Maxwell 基准给出。[原组与实物 ID](../evidence/inputs.csv)、[第一次确认](../confirmation/observations.csv)、[跨块材料](../offset_panel/observations.csv)、[新造六件](../shift_panel/observations.csv)、[闭腔](../cavity_contrast/observations.csv)以及[手册总表](../../experiment_handbook/OBSERVATIONS.csv)分别列出数据来源。Astra 负责物理假说、实验冻结、配对比较和判读，Sol 负责双先验训练、新组生成、闭腔物理实验和反序实测复演。仅新开域六件和新闭腔六件在本轮首次确认。另三组开域、原闭腔、五件越界和实物已有暴露史。这些材料后续均须标记为已曝光。切换档位、仪器、算法、噪声或时钟均不增加物体数。

## 2　从保存数组到表和图

从根目录运行。下列命令使用独立复算副本，按原冻结记录重生成表和图。前两份 seal 在核对原封存时保留原时间。材料与留出波在两道封存之后才用于评分。封存提供顺序和完整性检查，无法抵御有人改写所有档案。

```bash
name=pm_ext_p5_v2_physics_learning_breakthrough_20261212
U=research/$name
J=.artifacts/$name
R=$U/denoise
A=$J/denoise
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
set -e
python "$R/selection.py"
python "$R/seal_predictions.py"
python "$R/parent_gpu/paired_cost.py" seal
python "$R/assess_panel.py"
python "$R/diagnose.py"
python "$R/alarms.py"
python "$R/parent_gpu/paired_cost.py" score
python "$R/budget.py"
python "$R/parent_gpu/matched.py"
python "$R/repeat_noise.py" open
python "$R/review_cavity.py"
python "$R/repeat_noise.py" cavity
python "$R/noise_page.py"
python "$R/gallery.py"
python "$R/effects.py"
python "$R/tables.py"
python "$R/figures.py"
python "$U/fresnel_clock/recheck.py"
python "$U/build_site.py"
```

闭腔两条脚本还需要原高 Q 的 sealed.npz 与原装置文件，见[闭腔外部依赖](../cavity_contrast/EXTERNAL_INPUTS.csv)及[完整指引](../cavity_contrast/HANDOFF_ZH.md)。若只复算开域，可保留版本库中的闭腔表，跳过两条闭腔命令，噪声页面可直接读取已发布的闭腔表。实物 recheck 只复核两轮表中的排序、时钟与差值恒等式。对原始 TP 重新评分须按[实物交接](../fresnel_clock/HANDOFF_ZH.md)合法准备数据。准备好原始 .exp 后，另运行 [review_tp.py](review_tp.py)，它独立按物理键从最后两列复算 12 个主分数，不调用二轮评分器。

## 3　从新反演到封存

完整训练与数据生成分别见[首轮](../HANDOFF_ZH.md)、[守恒子格](../refinement/HANDOFF_ZH.md)、[全域细网](../native/HANDOFF_ZH.md)、[本轮双网络](../visible_prior/REPORT_ZH.md)和[新造波](../shift_panel/DESIGN_ZH.md)。本轮开发只读 1、3、5、7、9、0、2 号的合法波和前次三步、五步起点。冻结 [lock.json](evidence/lock.json) 后再装正式包。用新实测时钟重跑开发，若按原规则产生不同选择，保留为新试验，勿覆盖既有冻结单。

```bash
for group in dev old new offset shift stress; do
    python "$R/packet.py" make "$group" "$group-input.zip"
done
python "$R/parent_gpu/packet_parent.py" make parent-input.zip
```

每个输入包只传给自己的空工作目录。进入解压后的根目录，重新设定 R 的相对路径，各包只执行同名一行。开发、原组、越界和长预算使用同一 L4 实例，三组确认使用同一 T4 实例。两张卡各自顺序运行。每个正式条件从新进程开始，早先结果、标签、测得的留出波、评分程序和私有授权均不在输入包内。各 arm 的拟合输入只含该物、该档的原复波、噪声尺度与公共名义装置。母法另用原未舍入数据。日志名对应预算脚本的五次 BPS 预计算统计，保留原始标准输出。

```bash
R=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise
python -Bu "$R/execute.py" dev cuda 1,3,5,7,9,0,2 dev.zip >select.log
python -Bu "$R/execute.py" old cuda 0,1,2,3,4,5 old.zip >oldvolume.log
python -Bu "$R/execute.py" shift cuda 0,1,2,3,4,5 shift.zip >firstshift.log
python -Bu "$R/execute.py" offset cuda 0,1,2,3,4,5 offset.zip >freshvolume.log
python -Bu "$R/execute.py" new cuda 0,1,2,3,4,5 new.zip >oldblind.log
python -Bu "$R/execute.py" stress cuda 0,1,2,3,4 stress.zip >stressover.log
python -Bu "$R/parent_gpu/execute.py" >parent.log
```

将上述输出 zip 和日志传回离线复算副本。母法的输出名固定为 results.zip，放到离线目录时改名为 parent.zip。接收程序只填缺失文件。每次新反演都使用新的空结果目录，以及未生成 seal 的新证据目录。保留原开发起点、既有权重、上轮数据与锁定参数。在独立副本中，若从本轮附件起步，先把 denoise 的 results 和 parent_gpu 数值目录移至另一归档目录，保留原封存单在原副本里。若只复演正式任务，保留 28 份开发记录和 select.log，跳过开发包的接收与选型。

```bash
python "$R/packet.py" receive dev dev.zip
python "$R/selection.py"
for group in old new offset shift stress; do
    python "$R/packet.py" receive "$group" "$group.zip"
done
python "$R/parent_gpu/packet_parent.py" receive parent.zip
mkdir -p "$A/logs"
cp select.log oldvolume.log firstshift.log freshvolume.log oldblind.log stressover.log parent.log "$A/logs/"
```

接着运行第 2 节从 seal_predictions 起的脚本。若云端的 CUDA、驱动、精度、CPU 负载或 BLAS 实现变更，盒约束受理顺序、近似场初值和停止时间都可能有变化。按同一后端成对核对，避免用不同硬件的逐位差判定校准定理。

## 4　数组约定和时钟

- [预测目录索引](evidence/seal.json)给出每个进程的相对文件名。以 `old01_80_A.npz` 为例，coarse 是 12³ 六步展开及一次粗网物理精修，base 是五次守恒试探，U 是物理退化网络引导的全域终点。G、I、L 共用同一起点，独立向前。每个标签对应 x、material、fit、h1、h2。x 永远是 12³ 体平均，material 是实际计算波的 12³ 或 24³ 材料。U_raw、G_raw 是未校正的独立锚点波，不能参与选择。
- 母口径用 rel_l2、iou_30 和两道波合成 joint4。实际预测体用 native_l2、native_iou 合成 fine4。fine_rel_l2 另指将粗体平均重复后的误差。对老组还算 80 秒、历史逐件三倍及核腔条件 joint，四项均不劣的 strict 和[同卡两种判定](evidence/parent_speed.csv)。直接对照差按[两档合并](evidence/paired_material.csv)，[逐物删除](evidence/omit_one.csv)只检验敏感性。
- [主计时](evidence/budget.csv)从输入与权重至本路径全部末端预测。primary_with_diagnostics_s 包含中途预测。dispatch_s 包含冷进程启动、额外方法及原始网络直接读出，还有落盘。后两种不能互换。母法[原始时钟](evidence/parent_cost.csv)沿用母仓库已收费的求解及必要预测，冷进程与中间检查点开销另计。[同机摊销](evidence/matched_payback.csv)对三个时钟配对复算。所有历史时间、开发试错、附加控制训练都另列，不把诊断脚本计为推理。
- [交互图集](gallery.html)由原数组独立生成，显示时使用压缩量化，复波差在压缩前计算。完整值以 NPZ、CSV 为准。浏览器需支持 DecompressionStream。可替代阅读[逐件表](TABLES_ZH.md)、[同机汇总](evidence/matched_summary.csv)和[噪声推导](NOISE_ZH.md)。
- [打包脚本](package_round.py)只取预测清单、母法原始轨迹、指定合成数据、日志、权重与四份专题白名单。将其用于独立复算副本时，先准备相同结构的全套输出。任何会话配置、实物原始测量或登录凭据均不能加入数值附件。
