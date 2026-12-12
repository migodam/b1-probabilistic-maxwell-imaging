# 24³ 全域反演的复算与交接

**复算已经封存的 411 个端点无需重新训练，也无需重新求解 Maxwell 方程。** 若要从头复演，先单独打出合法输入包，再在隔离的 CUDA 工作目录执行。开域三组各六件，另有五件材料越界压力测试。已公开的材料与实物此后均属已曝光样本。

[结论](REPORT_ZH.md) · [试验约定](STUDY_ZH.md) · [冻结方案](evidence/lock.json) · [封存记录](evidence/seal.json) · [逐件表](TABLES_ZH.md) · [文件清单](evidence/package.csv) · [分项成本](evidence/account.json)

## 1　代码、数值包、观测

使用 [Inv_SLAM 研究仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 当前源代码。三份数值包都按仓库根的相对路径布局。在独立复算目录依次展开。

1. [P5-v2 原数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212) 含原带噪测量、标称设计、历史对照、200 件训练、25 件验证、5 件越界及粗网学习权重。原始训练、物理反投影及开发流程见[首次交接](../HANDOFF_ZH.md)。
2. [守恒子格数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212) 含学习延拓权重、开发时已锁定的五次试探起点、前次确认组和实物数值结果。入口见[守恒交接](../refinement/HANDOFF_ZH.md)。
3. [全域细网补充包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-overlapping-20261212) 仅增加本轮六件跨块界面材料、35 个开发及 101 个正式进程的数组和计时、生成与执行日志、闭腔 36 个端点及相关记录。实测原始波遵守原数据许可，另按[数据指引](../fresnel/HANDOFF_ZH.md)准备。对打平边界复算只须公开的内积表。

数据 ID 分别见[原组和实物](../evidence/inputs.csv)、[前次确认](../confirmation/observations.csv)、[跨块确认](../offset_panel/observations.csv)、[高 Q 闭腔](../cavity_response/inputs.csv)与[手册](../../experiment_handbook/OBSERVATIONS.csv)。三维设计来源为 Zheng Huijie 的 Port–Maxwell 研究和母基准。Astra 负责物理主张、冻结与裁决，Sol 负责独立几何与观测、相位引导、可解性证书、闭腔和实物分析等实现。原组和前次确认组的标签与历史报告已经公开，只有跨块组六件在本次首次评分前未曝光。五件压力和两件实物均未用于训练或调参，均曾报告。

## 2　封存复算路径

从项目根目录运行。依赖 [requirements.txt](../requirements.txt)。正式硬件、PyTorch、NumPy、后端及单进程时钟逐条见[进程表](evidence/jobs.csv)。不依赖特定操作系统的登录状态。使用独立副本避免覆盖自己的结果。

```bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
X="$U/native"
Y="$J/native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python "$X/validate.py"
python "$X/curved_selection.py"
python "$X/freeze.py"
python "$X/close_panel.py"
python "$X/score_panel.py"
python "$X/budget.py"
python "$X/effects.py"
python "$X/residuals.py"
python "$X/tables_native.py"
python "$X/gallery.py"
python "$X/figures_native.py"
python "$X/identifiability.py"
python "$X/frames.py"
python "$X/bounds_figure.py"
python "$X/fresnel_margin/recheck.py"
python "$U/build_site.py"
```

执行次序有意义。开发脚本读取七件独立开发的原受限端点和开发真值。close_panel 只看合法输入、锁定条件、预测、计时和原式审计，保存每次试探、端点和完整文件名，拒绝缺失的组。score_panel 在核对全体封存后才读离线标签与留出观测。原始封存记录是清单和顺序检查，不能证明文件未被人为替换。复算路径不需要带出控制凭据。

主输出按组、对象序号、dB、算法命名。例如 `old01_80_A.npz` 是原组偏心核的理想前端。`coarse` 是 12³ 七个粗步，`base` 是五次 24³ 守恒试探，`U` 是两次全域试探后固定主终点。I、L、S 只出现在非压力 A 上，按各自完整路径复算。每个端点有 12³ 均值 x、实际 material、拟合 fit、H1 和 H2 复数，以及分阶段的材料历史。父轮的方案元数据仍保留其第三次中间读出字段，本轮调用只导出第五次守恒端点。母合同的 `fine_rel_l2` 是将粗格均值重复后的误差。真实预测体用 `native_l2` 与 `native_iou`。四项字段的口径为

|字段|连续项|分割项|复波项|
|---|---|---|---|
|joint4|12³ 均值|粗格判定重复|H1、H2 同时通过|
|native4|12³ 均值|预测体|同上，保留前轮兼容口径|
|fine4|预测体|预测体|同上|
|joint|母合同|母合同|再要求时间、至少三倍历史时间比和适用结构不退|
|strict|同 joint|同 joint|再要求母合同四项逐一不劣于历史长程|

## 3　从合法输入重算

推荐使用独立 GPU 工作区。正式实验用单台 L4 完成原组四臂和全部压力材料，单台 T4 完成跨块组及前次确认组两臂，具体分配以进程表为准。主端点总是先求，其他条件分支不参与主求解。每个物体、每档和每臂启新进程，无跨臂及跨物体的场缓存。每组的压缩包包括公共物理文件、学习权重和分开的每件每档测量文件。求解器只从当前文件读取 y 与 sigma。冻结模型的 C 臂不加载学习权重。代码中仅使用档位来选择对应观测，实际计算用实分量的标准差。

```bash
python "$X/packet.py" make old old-input.zip
python "$X/packet.py" make new new-input.zip
python "$X/packet.py" make offset offset-input.zip
python "$X/packet.py" make stress stress-input.zip
```

将各包分别解压到空目录。以根目录为工作目录，重新设定上一节的 X 相对路径。每个工作区只运行对应一行，避免把任何离线真值、上次预测、私有环境或评分程序传入求解器。

```bash
python -B -u "$X/execute.py" old cuda 0,1,2,3,4,5 old.zip
python -B -u "$X/execute.py" new cuda 0,1,2,3,4,5 new.zip
python -B -u "$X/execute.py" offset cuda 0,1,2,3,4,5 offset.zip
python -B -u "$X/execute.py" stress cuda 0,1,2,3,4 stress.zip
```

开发复演另打 `python "$X/packet.py" make dev dev-input.zip`。在该包的两个洁净工作区分别运行下面两行。第一次用三个强度各四次，第二次以第一轮已选强度 10 做二次校正。最初的 21 份开发日志没有 curvature 字段，按未校正记 0。开发重新装配原场，正式组保留最近受理的开路场，这两种数值初值允许不同。

```bash
python -B -u "$X/execute.py" dev cuda 1,3,5,7,9,0,2 devone.zip
python -B -u "$X/execute.py" dev cuda 1,3,5,7,9,0,2 devtwo.zip --repair --options 1,10 --steps 3
```

工作区内每完成一条进程便更新一次本组结果包。返回离线副本时使用一个**空的结果目录**，将原目录和封存记录留在原副本。请在独立复算副本中使用下列命令，保留父目录的开发输入及权重。若复演时仍读原 35 份开发记录，只需分离 results 与 seal。接收程序只补齐没有的文件，不能把复算混进已有结果。

```bash
mv "$Y/results" "$Y/results_archived"
mv "$X/evidence/seal.json" "$Y/original-seal.json"
python "$X/packet.py" receive old old.zip
python "$X/packet.py" receive new new.zip
python "$X/packet.py" receive offset offset.zip
python "$X/packet.py" receive stress stress.zip
python "$X/close_panel.py"
python "$X/score_panel.py"
```

上述两次移动仅作用在独立复算副本。若要用新的开发结果，先在该副本把 `$Y/dev` 移到独立的存档名，再执行两次 `packet.py receive dev`。重新计算开发选型会核对既定答案。若选型不同，应保留其差异和新的试验身份，不能以新答案重写本次冻结时间。换显卡、BLAS 或求解精度可改变临界受理和计时，跨机器不保证字节相同。打包脚本 [package_current.py](package_current.py) 仅收录列明的数值文件，运行日志在 `$Y/logs`，不读取授权缓存。

## 4　专项复算

- [全盒连续性](radiation/REPORT_ZH.md)使用标准库核对有理数上下界，另有静态系数扫描。信息上限的计数只读取维数。有限精度场迭代的判停逻辑不在连续性证明内。
- [相位先验检查](../phase_prior/REPORT_ZH.md)独立核对体素范围、等变、边界和守恒。[跨块材料](../offset_panel/DESIGN_ZH.md)另给出完整的造波命令、坐标、种子、留出字段及噪声流。
- [闭腔专用交接](../cavity_response/HANDOFF_ZH.md)列出独立的 210 秒合同、36 个端点、裸阵留出复算与双精度检查。[实测排序稳定性](fresnel_margin/REPORT_ZH.md)只在既有已封存的实物预测上进行。实物原始 210 秒流程见[实测复演](../fresnel_strict/HANDOFF_ZH.md)。
- 三维交互图支持浏览器内置 DecompressionStream。材料显示按 \(1/4096\) 精度压缩，主阈值标签单独存储。复数预测的差值在压缩前计算，显示用复单精度残差，纸面和表格分数从原封存数组独立计算。波图包含所有 42 行通道与 24 码。旧浏览器可直接使用[逐件表](TABLES_ZH.md)和原始数组。
