# Paper B　数据、运行和交接

[主报告](REPORT_ZH.md) · [冻结](FREEZE_ZH.md) · [数值表](TABLES_ZH.md) · [推导](THEORY_ZH.md) · [三维与复波](explore.html) · [下载页](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-b-observability-20261216)

## 1　先看结论的适用范围

工作点、单位、四频、每频 20 的驻留和非负码集合均已锁定。S2 的局部秩分离在多种离散场解重现。增强边元加密层在球背景消元后 67 对 57，单侧压低两种标定功率后 58 对 57。没有获得跨离散器的绝对谱收敛，也没有在第二求解器上重选时序配平。盲测是独立新形状、独立装配、16³ 到 8³ 的积分全波仿真。绝对制造精度或新器件表现仍需独立数据。

十件材料和十台制造偏差现在都已曝光。此后重跑属于复现。如果改变布局选择、阈值、材料先验或频率顺序，应另记为同批探索。任何后续独立检验应先锁定修改再使用新的材料与装配。首轮冻结的可追溯记录见[本地提交](https://github.com/migodam/b1-probabilistic-maxwell-imaging/commit/28b10f061)、证据包的 `logs/freeze.log`、`logs/draws.txt` 和 `locked_predictions.json`。

## 2　最短复算路径

以现有项目根目录作为解压位置，或使用一个空目录。下载页的 **paper-b-study.zip** 含项目相对路径 `research/paper_b_observability_p0p1_validation_20261216/` 和 `.artifacts/paper_b_observability_p0p1_validation_20261216/`。后者是点号开头的数据目录，移动研究时需保留。可选 **paper-b-edge-fields.zip** 将 144 份场系数放入同一棵目录下的 `em/fields/`，用于逐单元重放。不依赖其他未发布的母工程数据。代码仓库网页可以直接看图表，运行最短复算需主包。

建议 Python 3.13、可编译 C++17 的系统编译器和单线程 BLAS。原机为 Apple M4 24 GB，Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。网格和排序依赖见[独立场版本](em/requirements.txt)。按已有环境安装相应依赖。以下命令假设已解压，且当前目录为项目根。

```sh
study=research/paper_b_observability_p0p1_validation_20261216
python3 -m venv .venv-paper-b
export PYTHON="$PWD/.venv-paper-b/bin/python"
"$PYTHON" -m pip install -r "$study/requirements.txt"
sh "$study/reproduce.sh" replay
```

**本轮已实际运行 `replay`。** 它不重做盲测。先读封存索引，直接从有限制造偏差与开路阻抗重算全部带噪观测，再从各端点阻抗重算原波、判定和投影恒等式，读取已保存的 H/O 复波核算评分。随后复算总谱与奇谱、证明变量对应的最大项、完整重扫主表使用的全码上限并重抽 10,000 次。输出进入 `replay_tables/` 与 `field_tables/`。同机六份再生成表与原表有效数值相同，含 50 行汇总、500 行逐件、528 行成对、24 行相关、82 行延长和 35 行复扫。重放只重新计复扫的时间。不同数值库在并列码或临近阈值时可有浮点差异。

- `sh "$study/reproduce.sh" figures` 用已存数组和表重画九套 PDF，在工作数据目录内写新图和交互页。
- `JOBS=2 sh "$study/reproduce.sh" fresh` 按相同种子生成并重求全部场解、估计、统计和图，默认使用同级加 `_repeat` 的目录。多次执行会复用该目录已存在的昂贵矩阵与预测。需要隔离运行时，可预先指定未使用过的绝对路径 `PAPER_B_WORK`。安装 Gmsh、PyMetis 和编译器后再执行。原机数值库版本与构网差异会影响逐位重复。先从存档网格重放的入口见[场解复算](em/REPLAY_ZH.md)。
- 本轮实际从头分阶段运行了正演、求解、场网格、统计与复核，并行时先后启动 5 个采集进程和 2 个常驻反演进程。另以相同估计函数并行算装配 7 及 8 至 10，主队列复用已存在端点。原日志及补充队列存于主包。`fresh` 汇编了这些步骤，未再用这个串联入口从空目录重复整场实验。原始耗时以首轮明细为准。
- 重放单个场解可执行 `PB_EM_PYTHON="$PYTHON" sh "$study/em/reproduce_em.sh" one S1 L2p 3000 sphere`。更换编号时使用下表中的文件层名。若另解压全场包，可设 `PB_EM_OUTPUT` 为独立输出目录并运行 `check`。该过程重组功率、材料、机械与四例重新分解，费用见[场解报告](em/EM_ZH.md)。

## 3　归档对应与已知差异

母稿位于 `research/paper_b_static_pltcm_tap/paper_b_pltcm_codesign.tex`。原设计路径为 `research/paper_b_pltcm_robust_design_20261213/`，原硬件路径为 `research/tap_tcm_hardware_codesign_flagship_20261213/`。保留这些原路径的可追溯性，独立解压后只运行本目录中的副本。

|需求|本目录入口与数据|
|---|---|
|几何、开关、驻留|[提取与逐项对应](extract.py) 读母工程的 `data/candidates.json`、高精度方案、`data/literal/plan.json`，以及原硬件的几何、辅助与早期方案。冻结结果在 [designs.json](locked/designs.json)、[schedules.csv](data/schedules.csv)|
|原模型|[源文件](src/) 含保留目录结构的 `common_b.py`、`fit_b.py`、`joint_bound.py`、几何切线、原积分核、无源拟合及微分。主拟合沿用 `fit_b.py` 调用的同一 `v.solve`，新批次用新只读加载器|
|可选母档比对|[record_design.py](record_design.py) 只在旁边具备完整原始母档时运行，本轮对照了几何、时序、四频微分和 16³ 参考数据。六套有对应归档的标称装配导数逐项一致|
|旧时序与主时序|[旧时序完整秩](data/previous_schedule.csv) 与 [主表](data/metrics.csv)。同一 S2 旧表球秩 77，消元 63、软化 67。共同候选池为 76、63、66。S1 两套球秩都为 40。主盲测仅用标记 `plan` 的时序|
|全码载荷|[端口组装与谱](spectra.py)、[全码](certificates.py)、[共享装配混合](joint_search.py)、[二次型重扫](all_states.py)。`locked/deriv_*.npz` 为 S1 已有几何微分，`empty_mixture.npz` 为原空场证明矩阵。`original_*.npz` 仅用来重放早期时序|
|独立电磁|[场程序](em/)、[构网与增补记录](em/EM_PLAN_ZH.md)、[静电修正](charge.py)、[差商](data/charge_derivatives.csv)、[支路功率](data/echo16.csv)|
|采集与求解|[生成器](generate.py) 负责物体、误差与扣空。 [标称切线](nominal.py)、[估计器](estimate.py) 只需标称模型与带噪输入。 [封存后评分](evaluate.py)、[交叉重抽](analysis_tables.py)、[逐频诊断](diagnostics.py) 处理评分侧数据|
|独立复核|[验证脚本](verify.py)、[场复核](data/fields_checks.csv)、[带噪波及端点复核](data/blind_checks.csv)、[切线验证](data/inverse_checks.csv)、[全码复扫](data/rescan.csv)|

原三层文件 L1、L2、L3 对应图 P1、P2、P3。增强层 L2p、L2r、L4 对应 E2、E2r、E3。静电修正 C1、C2、C2r、C3 使用同名文件。图中 Integral 对应数值表的 RWG。几何标签只用 S1、R1、R3、S2、S2*、G1、G2、G3。带星号布局在文件系统写为 `S2star`。两阶段条目使用 S1 的同一无源拟合输入。

## 4　数组与统计单位

[观测索引](data/observations.csv) 与项目[实验手册](../experiment_handbook/README.md)登记 940 个观测 ID。新材料族 `pb_observability_20261216` 有 680 条主动波与 20 条离线留出，另有 `pb_field_20261216` 的 240 个已知空场或标定球参考条件。编号 00 为标称，01 到 10 为十套误差。每个布局或频点都是配对条件。新物体只有十件，既有球不重复计数。

|工作目录内的路径|内容与访问边界|
|---|---|
|`legal/*.npz`|68 组带噪扣空主动波，`y` 维数 10×4×20×10。首维按材料 1 至 10 排列|
|`nominal/*.npz`|标称球实切线 1600×120、奇异值和分段计时。列随四频共享|
|`truth/inputs.npz`|细格真值 10×16×16×16，归一化位置、倾角、实阻、相位和复噪声。采集与离线用|
|`waves/*.npz`|每批十个 12×12 开路阻抗、空场、互易和方程残差。含唯一公共 3.60 GHz 外频批|
|`pred/`、`extended/`|512 维端点 `x`、四频阻抗 `z`、白化原残差 `raw`、逐步轨迹 `hist`、停止原因、分段计数和时间。标称累进与阻尼另存 `stage_x`|
|`held/reference.npz`、`held/pred/`、`held/extended/`|细网 H、O 和精确投影，全部端点用公共 S1 重算的 H、O。只在写定预测后产生|
|`em/mesh/`、`em/S*.npz`|8 套网格及 240 套端口矩阵。空场与 8³ 球保存 `z`、`dz`、`dg`，分别为十二口、512 材料列和 48 机械列。16³ 球用于功率对照。`meshPilot/` 保留早期反例|
|`spectra/`|各层实雅可比、上三角主动波、十二口和奇谱。上界子目录存投影、共同补偿矩阵、迭代轨迹、混合及极值码。`input_S1_*.npz` 可直接从已保存系数重扫原积分上限|
|`em/fields/`|另包 144 份体场与片电流系数。[场文件清单](em/PACK_FILES.csv) 仅收独立场六层。另 96 个局部修正结果见[明细](data/corrected_fields.csv)|

`data/results.csv` 的 `strategy` 是策略，`method` 是实际读取的估计。未触发切换时两行共用一个解。`rms` 一律指表中末点原物理残差。触发根据同一条件的 `zero` 行判定。`total_sec` 和 `total_calls` 包含触发前的直接解，`sec` 与 `nfev` 是末次拟合。`all_estimates.csv` 一行一份实际求解，含延长。`per_target.csv` 的标称逐件区间留空，因为每件只有一个标称条件。`pairs.csv` 的 `paired_median` 是逐件差中位数，`median_gap` 是总体中位数之差，`all_wins` 等列计逐次交叉结果。`both` 指 H 和 O 误差同时不超过 0.10。

## 5　失效与实现记录

- 晚期收紧上界仅改变数学证明，见[完整上限](data/all_bounds.csv)和[原始层松弛](data/uniform_information.csv)。两档较粗边元在消元后仍不能判定。整数上限的余量小，不能直接转移到其他场解。
- 加密过程曾出现细长空气元和近零体积元，处理过程见[场设计记录](em/EM_PLAN_ZH.md)。S1 为半域，首次附加差商误用了非镜像材料方向，已改为镜像对称方向并重算，S2 仍用全域方向。该差商不独立验证 S1 奇子空间。C 系列为事后误差归因，未参与盲测。
- 初次复用原全码代码时它还从原目录读取极值项，适配后让枚举与复核都使用当前场系数。旧时序早期只算已知装配，S2 的占位装配矩阵在第一次旧时序容差计算前已换为该时序自身归档切线，并用旧档三套谱重核。已知装配的矩阵不受影响。
- [实测时间](data/costs.csv)按求解分项累加。正演含装配和场求解，不计噪声打包。反演不含共享模型载入，包含实际无源估网。额外静电修正的计时从补偿块准备后开始。机器并发，峰值指进程驻留量。另见[基础场计时](em/costs.csv)。失败先导、等待、文件写盘、整理和作图未合入算法时间。
- 论文图 [布局](figures/layouts.pdf)、[上限](figures/rank_bounds.pdf)、[谱](figures/spectra.pdf)、[收敛](figures/convergence.pdf)、[交叉盲测](figures/paired.pdf)、[十件切面与体视图](figures/materials.pdf)、[初值](figures/initialization.pdf)、[阻尼](figures/damping.pdf)和[逐频](figures/frequency.pdf)均用英文矢量元素。交互页按需在浏览器内绘制，显示数组用单精度，原始数值包保留双精度。
