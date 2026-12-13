# Pillar 2 复现、观测与成本

[研究报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [装配与电路](HARDWARE_ZH.md) · [逐件剖切](explore.html) · [源代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/tap-tcm-hardware-codesign-20261213/research/tap_tcm_hardware_codesign_flagship_20261213) · [复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tap-tcm-hardware-codesign-20261213)

## 1　从哪里开始

进入 `research/tap_tcm_hardware_codesign_flagship_20261213`。本轮全波实现由 Python 驱动双精度 BLAS 和 C++17 奇异求积核。原机为 macOS arm64、Apple M4、24 GB、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1。建议使用 64 位 Python，系统安装支持 C++17 的编译器。脚本有 macOS 与 Linux 的动态库分支，测量来自 Mac。项目外独立解压可用以下命令。

~~~bash
python3 -m venv ../.venv-pillar2
export PYTHON="$PWD/../.venv-pillar2/bin/python"
"$PYTHON" -m pip install -r requirements.txt
export P6_SCR="$(cd .. && pwd)/tap-pillar2-scratch"
bash reproduce.sh --arrays
bash reproduce.sh --verify
bash reproduce.sh --main "$P6_SCR/repeat-main"
~~~

`--arrays` 在已归档的材料、估计和端口波上重算 898 条主表记录。`--verify` 另行组装电磁模型、在 12 组回波上验算 Schur 消元和随机方向导数、复算两批共 64 个主动波端点及其留出、复核结构先验留出，再运行模态、上限及表面子检查。已在新缓存运行。`--main` 在指定的全新目录中，以已保存的同一份带噪主动测量重新运行两批四臂，遇到已有目的目录会退出以保留证据。实跑 64 件次的估计相对差全为零，跨平台的浮点舍入可能改变停止轮次。

~~~bash
bash reproduce.sh --figures  "$P6_SCR/new-figures"
bash reproduce.sh --redesign "$P6_SCR/new-design"
bash reproduce.sh --full     "$P6_SCR/new-simulation"
~~~

- `--figures` 重绘主图、全部三切面和交互网页。专题图见 [模态](modal/reproduce.sh)、[全态上界](ceilings/reproduce.sh)及[表面](surface/reproduce.sh)入口。
- `--redesign` 从候选搜索重做布局、标定及两种电路选码。`--full` 固定已交付设计、种子与合同，重建测量和反演，再运行各专题。两条长流程分步骤运行过，未将合并后的全部长命令再从头串行重跑。`--full` 的参考输入被移到新目录的 `reference` 子目录，原包不改写。表面分支单独输出到 `surface-run`。需要纸面逐码重新计算的有限幅度证明可从 `ceilings` 执行 `python verify.py --secants`。
- 只重算几何先验可用 `bash shape/reproduce.sh both 新目录`。`score_shape.py` 默认评估 `shape/data` 下的锁定输出，复制到独立工作副本中评分。图表和交互页面分别由 [atlas.py](atlas.py)、[figures.py](figures.py)、[viewer.py](viewer.py) 生成。站点正文用 `python render.py`。
- 整个完整工作流包含大量几何重装配和五频前向，建议预留数 GB 缓存和至少 8 GB 可用内存，分支顺序执行。默认 BLAS 单线程。`P6_SCR` 需指向当前研究独占的缓存，改动核、几何或单位后应使用新目录。不要把虚拟环境和缓存放在会被重复复制的研究目录中。

## 2　数据来源与隔离

[开工主张](CLAIMS_ZH.md) · [首批冻结](FREEZE_ZH.md) · [确认预案](CONFIRM_ZH.md) · [几何约束冻结](shape/FREEZE_ZH.md) · [原始观测 ID](data/parents.csv) · [本研究 498 条观测视图](data/observations.csv)

|材料单元|来源、独立性与用途|
|---|---|
|pmpc09_3d_01…06|Zheng Huijie 项目，Inv_SLAM 于 20261209 生成的历史材料，已曝光，见 [原始 12³ 数组](kernel/data/parents.npz)。开发与衔接|
|tap13_01…08|Inv_SLAM 本轮生成的首批 16³ 合成介质。主实验完成后暴露，补充结构先验及电路不作新盲测|
|confirm13_01…08|原分布另抽种子，补充先验流程先锁定，随后向拟合进程提供合法输入。逐件独立，确认材料与首批分表|
|p6v2_star_01…06|P6-v2 已曝光星形界面，沿用噪声方向，重新生成有壁阵列数据。单频表面分支，不与体素队列合计|

新件无外部测量或训练。种子、标签和留出均已归档解封。分离依赖程序角色与读入路径，没有对研究人员建立独立保密服务器。几何制作者、裁决者了解材料分布。未用确认成绩选择输出。先验补充实现者已知首批自由解的部分表现。历史结果 [P1](data/history_p1.csv)、[P6](data/history_p6.csv)、[P7](data/history_p7.csv)作为参照，原始波因天线、端接和驻留改变不能替代新观测。

### 目录与字段

- `data/legal/S1_main_new.npz` 等共 33 份带噪包。`y[j]` 维度 4×20×10，按频率、槽位及四口上三角顺序。`empty` 是空场复波，`zopen` 是对应真实空网络。主估计只用 y 与标称正演。仅指明锚定的条件读实机空阻抗。`bench_*.npz` 是台架模拟。VV 完全复用 S1 的 y。硬件时隙和权重按 [主线](data/plans.json)或[分支改版](data/split_plans.json)读取。
- `data/offline/waves` 保存每个物理结构的 12×12 复阻抗、空场、物体 ID、几何、残差和时间。`hold_*.npz` 中 H 和 O 是未输入的匹配差分波，`_obs` 是一次同方差噪声。`blind.npz` 和 `confirm.npz` 含真值，生成器为 [specimens.py](specimens.py)。不将任何离线文件作为在线输入。校准球是设计标准件。
- `data/fits/装置_环境_批次_损失_校准/NN.npz` 含 x、端阻抗 z、主动白化残差 raw、停止原因 stop、投影梯度 kkt 与完整 hist。hist 列依次为代价、白化残差平方、惩罚、阻尼、接受位、正体元数、状态残差、原波残差范数。`reads.npz` 在固定输出后才产生。共同、设备自身复波和含噪评分分列。`VV` 下 `affine` 是自由估网加一阶项，`passive` 是无源居中，`corrected` 是无源加一阶项。无源估网的 vlog 记录外步、内步合计、末步与最大内残差、原波白化范数及最小电阻特征值。每个凸切线最多 160 次内迭代，首批无源加一阶项的末步内残差最大约 $2.96\times10^{-6}$，没有认证非线性全局最优。
- [原指标](data/samples.csv)在真值格的物理分片常值参考上评分。`projection` 是真实格平均能达到的最小相对误差。`proj_err` 和 `proj_iou` 以投影真值作分母或支撑。`volume` 是支撑体积比，`mass` 是对比度积分比。`H_abs` 等按复通道 RMS，`H_sigma` 按两实轴归一。`dual` 是两个清洁波阈值，`all` 再交图像阈值。`_own` 列更换成自身测量任务。另有 [汇总](data/summary.csv)、[同物配对](data/pairs.csv)、[带噪检验](data/observed_checks.csv)、[真值格下限](data/specimens.csv)。
- `shape/data` 保存 48 个结构预测及 624 次候选原波，`x` 是实际 8³ 解，`x16` 为界面取样。[主批候选收据](shape/data/train_new.csv)与[确认候选收据](shape/data/train_confirm.csv)由不读真值的核验程序生成。`surface`、`modal`、`ceilings` 的专用数组及复算说明分别在子报告。

## 3　费用、运行边界和修正

以下单位为秒和 MiB。记录每个进程在对应调用时的累计峰值驻留内存。墙钟为分项之和，包含系统竞争，有同时运行的其他科研任务。计算中重复读取和重装配分列，不能把表格当作单次端到端耗时。编译、解释器启动、站点生成、档案传输和图形排版不计入求解器。

|分项|墙钟|CPU|峰值|
|---|---:|---:|---:|
|5³ 筛选相关模型，140 个缓存条目|429.1|415.8|407|
|8³ 主金属模型，40 个条目|161.6|155.1|806|
|10³ 主金属模型，10 个条目|196.0|57.5|1036|
|16³ 标定球，八组|48.9|47.5|739|
|主计划 / 改版选码与配平|14.8 / 7.5|11.5 / 7.4|322 / 341|
|全模重构及截断复核|83.31|75.40|788|
|两个 96 轮矩阵上界|73.87|72.45|450|
|连续 Q 全区间|33.30|27.37|184|
|历史 12³ 全态规划|164.64|60.44|373|
|18 组有限幅度判别|259.96|183.75|316|
|历史 / 首批 / 确认参考波|52.4 / 335.6 / 372.0|47.1 / 299.4 / 266.8|3264 / 3264 / 2128|
|半量 / 全量装配参考波|244.3 / 497.1|237.6 / 301.0|2147 / 3118|
|粗 / 细金属参考波|285.9 / 502.4|182.5 / 394.5|1896 / 2879|
|12 组装配导数 / 几何消融|173.7 / 44.9|172.5 / 44.9|389 / 471|
|898 次拟合，含补充与已报告的敏感性|1465.0|988.1|1372|
|13 个预算复算 / 40 个旧校准对照|20.6 / 22.2|20.6 / 21.4|525 / 776|
|两批几何先验增量，含独立重放|72.45|68.42|439|
|S2 六阶表面 / FFT-VIE 全候选拟合|20.70 / 85.02|19.05 / 77.97|489 / 1125|

模型条目是缓存生成时的调用记录，已存在的模型复用不重复加费。主表每例 `wall` 和 `cpu` 从构造该例拟合问题开始，含估网。首次取各组模型及建立配置的 `setup_sec` 在同组首个文件计一次，全部正式组约 61.01 s，部分包含首次模型构造。10³ 须另加同臂 8³ 前缀。评分重建、注册与训练外检查单列。[按原始包计费](data/costs.csv) · [模型与互易性](data/mesh.csv) · [独立细网测量](data/truth_cost.csv) · [装置复核](data/audit_physics.csv) · [主解重投影](data/audit_active.csv) · [选码复核](data/audit_cholesky.csv) · [体积格林核复核](data/independent_dyad.json)

- 历史最初 24 次预算的估计以 `initial` 保留。正式重算统一 48 次。两批名义 8³ 主反演无触顶。公差与金属干预中 13 件次触及 48 次，按停止原因选取，从零重放到最多 144 次。全部在 50 至 74 次内按目标或步长停止，单例 L² 变化最大 .078。原表仍按共同预算。[重放](data/continuation.csv)
- 最初 VV 的 anchor、bench、survey 两阶段分别用了标称空场和实机锚定空场。修正为两段一致，重算粗细网 anchor 和全量装配 anchor、bench、survey 共 40 个端点。未修正数组在 [独立留档](data/errata/)，不进入汇总。两批名义数据无该分支。无源加一阶项在修正后运行。
- 主机批量 slogdet 曾给出浮点警告。全部 24 套选码均以 Cholesky 对角和重算，最大命令及权重差为零。更换数值库时以交付计划做主实验，重新设计需单独检查。
- 细金属 3492 边和体积正演 16³ 是本次预算边界。只对真值中非零极化列求解的消元是生成端精确加速，估计端不知支撑。自由体元逆网为 8³、另有 10³。未使用 12³ GPU 反演。噪声与开关公差没有实机测量认证。

## 4　后续研究的分界

优先检验平顶、固定倾角和错高，重新配平回波再测。真实工装需要验证空口和内部标准体的复波，不宜只凭空网络误差标定。只有在类别预先有物理依据、误分率和有效驻留满足上界时才可搬用四倍信息例。已公布的两批材料今后都是暴露集。
