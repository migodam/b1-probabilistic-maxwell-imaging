# Paper A　数据、复算和稿件交接

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [预注册](FREEZE_ZH.md) · [图表索引](archive.html) · [交互切面](volume.html)

**完整复现入口**　[下载带原波、回调、材料和程序的 ZIP](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-a-vpd-p0p1-20261216/paper-a-vpd-p0p1.zip) · [项目源码目录](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/paper_a_vpd_p0p1_validation_20261216) · [研究网页](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_a_vpd_p0p1_validation_20261216/)

## 1　研究状态与材料来源

18 个独立三维材料由 Inv_SLAM 项目的 Astra 与 Sol 在本轮生成。形状族和坐标约定来自项目已有的 objects3.py。新材料用独立 PCG64 种子、参数与内部介质分布。Y、H、E 各六件，已有成绩的材料全部视为已曝光。原腔与长腔、积分与差分、不同扰动和噪声条件都按件配对。后续验证新方法时应另冻结新材料。本轮无训练集、无神经网络、无实物来源。原论文和历史成绩没有改写。

|阶段|输入和状态|处理|
|---|---|---|
|开工|手册、母研究及论文 A 稿件|02:43:57 +08 形成只读[冻结记录](FREEZE_ZH.md)，早于本轮新目标和首次正演|
|独立 Y|开发件先比较 40、60、80 格|固定正式 80 格。追加 100、120 格开发件只为揭示离散边界|
|评分前补充|已见 Y 正演差异，尚未读 Y 反演成绩|[两档完整反演](SUPPLEMENT_ZH.md)，Y 和 Y60 都封存后评分|
|评分前补充|E 长腔已开始计算，成绩尚未读取|增加同六件原腔 twin。首次评分请求被程序阻止，待两箱齐备后才评分|
|事后归因|已读 Y、E 组结果，H 组尚未评分|[同物积分对照](ATTRIBUTION_ZH.md)标为 YI。新增参考面交叉计分和最优材料表示的离线回放，见[推导第 5 节](THEORY_ZH.md)|
|硬件组|全部 400 批估计和七频预测均先锁定|对 H 的 1,200 份结果一次性评分。每个条件两种输入各有同样预算|

冻结记录为同一工作区中的事前文件，未作外部时间公证。远端反演作业只接收训练文件、公开几何及所需算法源文件。未复制目标生成器、真值、留出通道、其他方法的成绩或测试波形至反演输入包。不同条件的预测按文件独立保存。程序按指定路径读取，复算包为便于查阅才把采集、反演和评分材料汇合。

## 2　母研究对应关系

论文对应项目内的 `research/paper_a_highq_vpd_tap/paper_a_vpd_highq.tex`，重点核对其中的 Mathematical Insight、Proposed Method、Numerical Examples 和 Discussion。稿件不作为运行依赖。本目录自带原研究的计算源文件子集，不需要改动母研究路径。可回查[母研究目录](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/tap_highq_port_damping_flagship_20261213)与[原实验设计](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tap_highq_port_damping_flagship_20261213/vpd_evidence/design.html)。

|本目录入口|复用与新增的范围|
|---|---|
|[采集定义](design.py)、[体模](specimens.py)、[条件分派](cases.py)|沿用 [field.py](source/field.py)、[objects3.py](source/objects3.py)，换种子、材料纹理、几何与端口误差|
|[独立差分](yee_forward.py)|复用 [yee.py](source/vpd_evidence/yee.py) 的三轴正交变换与差分核。正式材料边采用体积交叠、块迭代和显式残差|
|[积分正演](ideal.py)、[壁面](walls.py)、[条带](strip.py)|沿用 [dyad.py](source/dyad.py) 的电场格林核。六面阻抗、短带电流及其馈电网络仅进入数据端|
|[读数](packet.py)|名义空场、真实空场、相位、噪声及训练包在此形成，训练时不读这个模块|
|[反演](invert.py)|[fit.py](source/fit.py) 提供名义系统。[compare.py](source/vpd_evidence/compare.py) 的 compute 与 Matched 直接执行原算法。[subspace.py](source/vpd_evidence/subspace.py) 提供三维 S-DBIM-LM。文件分派、已知几何、计时记录和设备外壳在外层|
|[留出预测](replay.py)、[评分](score.py)|先独立计算 8³ 名义模型的 6+1 频预测，再读 16³ 原生材料和仪器信号。按各体素真实交叠体积评分|
|[局部分析](mechanism.py)|复用 [local.py](source/vpd_evidence/local.py) 的方向分解。真方向和质量诊断全部离线|
|[误差和失效](diagnostics.py)、[物理偏差](physics.py)、[求解器互换](attribution.py)、[参考面互换](planes.py)|使用已封存的估计、模型和真值，不回写求解器|
|[成本](accounting.py)、[正演分项](expenses.py)、[图](artwork.py)、[网页](build_site.py)|按每个批次记录计时，图中数值来自评分表。网页由 Markdown 和离线数组生成|

关于原评阅的处理，正文围绕初始符号、同残差下的不同切线、受限与混合频带的分化以及差分数据四个问题。有限端口下的材料零空间继续保留。只把 45 秒内的候选当作可选终点，充分方向界需要独立的质量先验与模型误差界。此次不扩大历史频率相图或重做四驱动口切换。Yee 和有限导体的物理差异都有单独对照。

## 3　从已保存读数复核

解开 ZIP 后进入 `paper_a_vpd_p0p1_validation_20261216` 目录。建议在 Linux 或 macOS 使用 Python 3.13，数值库限制为单线程。核对已存结果只需 NumPy、SciPy，脚本在临时目录生成重算表，退出后自动回收。它不改动原始数据和主表。

~~~bash
python3 -m pip install numpy scipy
bash reproduce.sh verify
~~~

[复核程序](verify_saved.py)检查训练参考面、各噪声范数、候选时间、原物理残差、每个数据选峰的八个备选、45 秒内的最小值索引、保存的体素数组、留出预测与最终计分一致性。这一步重算分数，复用已存的七频全波预测。重新解场和重新选解用下述 refit。

### 重新执行冻结反演

保留一份全新结果，目标目录必须尚不存在。设置 PYTHON 可指定 Python 解释器的绝对路径。refit 从完整 ZIP 复制既有带噪训练包，重新求解并输出所有留出预测，之后才把评分材料复制到该运行目录。

~~~bash
python3 -m pip install -r requirements.txt
bash reproduce.sh refit ../paper_a_refit
~~~

原运行在 CUDA 13.0 的 NVIDIA L4 和 Tesla T4 上采用 Python 3.13.18、PyTorch 2.14.1+cu130、NumPy 2.4.6、SciPy 1.16.3。不同 GPU、驱动或库可能导致候选被选取的时间和数值有变化。45 秒限制保持原样。锁定结果以 ZIP 内实测记录为准，未要求跨硬件逐位相同。

### 从材料种子重新开始

新生成正式差分观测还需要匹配设备的 CuPy。原始 Yee 环境为 CuPy 14.0.1。先执行上述依赖安装，再按运行机的 CUDA 版本选择包。下例针对 CUDA 13。脚本按顺序重放，同一设备上不并发多种反演方法。原研究的采集与后处理有并行，重新执行的自然经过时间会不同。

~~~bash
python3 -m pip install cupy-cuda13x==14.0.1
bash reproduce.sh all ../paper_a_all
~~~

[执行顺序](reproduce.sh)先做独立开发件的收敛检查，再生成材料、解正演、组成训练包、运行反演、锁定预测、评分、生成诊断与图。CPU 本地汇总使用 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1。图用 Matplotlib，网页转换用 Python-Markdown，理论页由 MathJax 排版。完整归档中直接打开 volume.html 即可离线浏览。若需重新生成已发表的 HTML，可在含原报告的归档副本中执行 `python3 build_site.py`。重算脚本不把原文中的结论套在其他硬件产生的新表上。

## 4　定位任一观测、估计和时间

[观测表](observations.csv)共 840 个视图，其中训练视图 300 个、原始带噪训练块与两个留出视图共 540 个。实验手册的三个数据族为 `vpd16_yee_20261216`、`vpd16_device_20261216`、`vpd16_box_20261216`。ID 由前缀、材料、装置、带和视图构成，例如 `a16_Y04_yee_II_cal` 与 `a16_Y04_yee_II_device_H2`。ID 的末段说明观测版本，跟随同件材料配对。所有文件路径相对本目录。

|文件或字段|读法|
|---|---|
|`data/train/yee_II_cal_1.npz`|三件带噪 6×16×16 训练 S、六频 GHz、SNR、Q。批号 0 对应件号 1–3，1 对应 4–6，Y04 是第二批第 0 行|
|`data/offline/Y04.npz`|16³ 原生对比度 x 及生成参数 meta，仅用于真值评分|
|`data/offline/yee_04.npz`|T、T0、nom 为 11×18×16 无噪真实加载、真空场和名义空场。IIS、IIIS 为带噪原始 S。IIH1、IIH2、IIIH1、IIIH2 为 T 单位下的带噪留出。H2 两带同频|
|`data/fit/yee_II_cal_1_VPD.npz`|x 为 3×512 终点。states、raw、error、aux、tones、best 和 clock 保存完整候选与时间。idx 为零基索引。旁边的 JSON 保存设备、开销和选峰记录|
|`data/replay/yee_II_cal_1_VPD.npz`|T 为 3×7×18×16，频点顺序见[频率表](tables/frequencies.csv)。回放检验全部原始读数，不压缩上三角|
|`data/Y_images.npz`|x 顺序与 [Y_results.csv](tables/Y_results.csv) 严格对应。Y60、YI、E、E0 和 H 同理|
|`data/yee`、`data/ideal`、`data/walls`、`data/strip`|独立求解器与各类生成端的物理数据、数值残差、时间和设备信息。相位从名义 H 数据构造。条带额外保存 18 口阻抗、匹配网络和参考面波|
|`data/offline/mean_*.npz`|用已知真值平均得到的离线 8³ 参考模型，不能作为自由体素算法的预测|

方法字段 DBIM、Reverse、Frozen、SDBIM、VPD、Probe 依次表示 DBIM-LM、Rev-Hop、Fixed-12、S-DBIM-LM、VPD-12、Data-Driven VPD。文件中 raw 为不校准，cal 为加性空场校正，base 是几何已知的积分对照。yee、y60、yie 分别为主 Yee、第二档 Yee、同物积分，long、twin 分别是长腔、同物原腔。ideal、edge02、edge05、phase1、phase2、phase5、cu、surf300、strip、combo 是十个 H 条件。

主列为 fine_rel、fine_iou、H1、H2、joint。rel 和 iou 只作投影诊断。fine_inside 为真支撑内相对误差，fine_background 为真支撑外的估计对比度均方根，fine_volume 为预测和真实支撑体积比。failed 表示错过的项目，waves 是相同一件的两个留出是否一起达标。train 使用含噪观测和名义扣空分母。training_clean 改用真仪器扣空分母，且按原始或扣空臂转换预测。裸波误差、总波相对误差和带噪留出保留在对应后缀列中。

## 5　费用和运行异常

主研究共有 444 批，两个评分前补充为 24 + 20 批，事后积分对照为 24 批。每批三件，分别留存 512 份独立时钟和 1,536 行成绩。Y、Y60、YI、E、E0、H 名义、三档相位和两种壁面在 L4 运行，两种尺寸、有限天线及联合条件在 T4 运行。相同仪器的全部算法同机比较，禁止用不同设备的秒数相除来断言方法加速。

- [批量总计](tables/cost_totals.csv)只计一次每个时钟。[逐设备](tables/costs_by_device.csv)和[逐方法](tables/costs_by_method.csv)是不同汇总口径。共享模型装配落在当频带首个处理的方法上，不纳入算法间时间比。单件成绩里的 batch_wall_s 在三行中重复。
- wall_s 从读取带噪包前的同步点开始，含在线选峰、全部候选、实际物理复核及返回前同步。setup_once_s、save_s 分别为共享系统装配和压缩存档计时段，后者不含最终 JSON 写入。replay_setup_s、replay_pack_s 和 replay_s 是独立验证计算，最后一项在压缩预测文件前停止。
- [正演时间](tables/costs_forward.csv)和[单件计时](tables/generation_costs.csv)分列。六面两种导体只按 pair_wall_s 每件取一次。条带独立细分验证使用最后一行的累计用时。远端 CPU 并发计算 H 名义六件、两种表面 H03–H06 和两种条带 H02–H06，合并经过 485.415368 秒。H01、H02 的壁和 H01 的两套天线由本地机完成。E 长腔在本地六件全数落盘后停止该队列，其余 H 作业切到单独队列。
- [实际调度记录](tables/dispatch_costs.csv)给出启动、执行和传输的单独计时段。其中远端执行包含求解与回放，不能再与算法时间累加。[评分和诊断时间](tables/analysis_costs.csv)来自离线过程。不同设备、并发进程的工作时间相加不等于用户等待时间，申请设备和写报告的时间不混入求解，未估算货币费用。
- 初次申请 A100 未分配，H100 不可用，未运行求解。名义 H 队列一次连接丢失，首档相位一次服务不可用，均在产生该次的首个训练候选前恢复。这些通信开销不算作额外的材料尝试，传输表列出了失败项。

如需手动续跑，应在同一运行目录恢复缺失的独立条件。已有完整估计或预测的条目会跳过。任何更改峰值、迭代步数、总预算、模型或校准的后续尝试均应另记实验。新增独立材料前不能把已公开的标签重新当作未见真值。
