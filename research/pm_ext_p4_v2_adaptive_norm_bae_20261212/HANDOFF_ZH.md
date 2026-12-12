# P4 第二轮复算与交接

[中文报告](REPORT_ZH.md) · [机制与反事实](MECHANISM_ZH.md) · [推导](THEORY_ZH.md) · [切片及逐码波](viewer.html) · [数据与复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p4-v2-adaptive-norm-bae-20261212)

项目路径为 `research/pm_ext_p4_v2_adaptive_norm_bae_20261212/`。本轮沿用 Zheng Huijie 的 [母论文 v8](../port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md) 和 [P4 初轮](../pm_ext_p4_noise_norm_bae_20261212/REPORT_ZH.md)。原始问题与决策时间见[研究路线](TASK_RESUME.md)。计算使用合成波，无实物板实测。旧数据和已发表基线有暴露，确认性判断须以冻结方法、隔离重放和完整反例为界。

## 1　从存档数组开始

将 Release 的 `pm-p4-v2-replay-20261212.zip` 解到空目录，保留根下隐藏的 `.artifacts` 与 `research` 两个同级目录。在根目录运行。Python 3.13 环境依赖见 [requirements.txt](requirements.txt)。只想看结构可直接打开 `viewer.html`，不需要 Python。

```sh
D=research/pm_ext_p4_v2_adaptive_norm_bae_20261212
export PYTHON=python3
python3 -m pip install -r "$D/requirements.txt"
bash "$D/reproduce.sh" replay
```

`replay` 从已存端点重算先验留一、谱、积分、材料、H1/H2、负对照、触点和扫频，复核闭腔的所有工作量与时限行，再生成三维图和交互切片。闭腔 SVG 从该分支 `run_b.sh figures` 生成。`arrays` 只跑主要数组、几何与风险复算，跳过各分支的附加绘图和诊断。`plots` 从已有总表重新生成上层图。两个解释器分开时将 `PYTHON_FREQ` 指向装有 scikit-rf 的 Python。`render_site.py` 在 Markdown 文件上运行，页面无需联网即可读正文与图，公式排版使用 MathJax。`register.py` 仅用于登记总手册。它不参与任何评分。

### 从头求解

建议在具备 CUDA 的云实例使用下面的模式。单条命令可以串行运行全部分支。不要覆盖存档目录。`full` 创建新副本，`resume` 只在该新副本的根目录中续算。硬件、NumPy、极点重定位、迭代停因与初值浮点舍入能改变个别端点。

```sh
D=research/pm_ext_p4_v2_adaptive_norm_bae_20261212
export PYTHON=python3 PM_DEVICE=cuda B_WORKERS=2
python3 -c 'import torch; assert torch.cuda.is_available()'
bash "$D/reproduce.sh" full /content/pm_p4v2_new
cd /content/pm_p4v2_new
# 中断时才需要
bash "$D/reproduce.sh" resume
```

`PM_DEVICE=cpu` 适用于无 GPU 的远端。Colab 本轮 GPU 为 L4 和 T4，统一禁用 TF32，默认进程显存比例上限 0.40。未在用户电脑上执行主三维场队列。CPU 工作进程限制为单个 BLAS 线程。闭腔配对作业在 L4 实例的 CPU 上，三臂在用户级独立双核 CPU 实例上。云端任务的延迟含共享设备负载，不用异机耗时判断方法优劣。CPU 入口与带 GPU 的完整重跑共用同一份物理公式。需要安装与设备匹配的 PyTorch。原运行 Linux x86-64，Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，PyTorch 2.14.1+cu130。Mac 只做输入准备、小型数值与码层核验、数组评分、制图和排版。

## 2　单包自动估计

[engine.py](engine.py) 用采集协议的实际字段选择物理模型。输出需指定新的 `.npz` 路径。命令中的编号仅选择输入，算法看不到真实故障次数。闭腔默认使用所给全部频率，限定单频可加 `--bands 1`。扫频只加载 C 包指向的同一次 A/B 前缀。自由空间指定公开码本、几何和报告分辨率，求解器只从输入包读取 `y` 和 `sigma`。即使预先提供了先导解或预测状态也不会把它读入。

```sh
D=research/pm_ext_p4_v2_adaptive_norm_bae_20261212
J=.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212
python3 "$D/engine.py" "$J/legal/n16_0_ideal.npz" out_ideal.npz --grid 16 --design "$J/legal/design16.npz"
python3 "$D/engine.py" "$J/codes/legal/000.npz" out_code.npz --grid 12 --design "$J/legal/design12.npz"
python3 "$D/engine.py" "$J/four/observed/c300.npz" out_four.npz --grid 12 --design "$J/legal/design12.npz" --contact-refine
python3 "$D/engine.py" "$J/b/legal/07.npz" out_closed.npz --bands 1
python3 "$D/engine.py" "$J/freq/inputs/c/073546a891005f35e5bb.npz" out_sweep.npz --ab-dir "$J/freq/inputs/ab"
```

自由空间输出 `x` 是中间网格的隐材料，`x_projected` 是报告所用体积平均，`h1` 和 `h2` 为物理预测。闭腔单包输出材料和训练波，留出由 B 的独立读出器生成。三臂返回 `q` 与 `X`，以及触发统计和有理阶数信息。没有单包调用具备查阅评分真值的接口。批量实现共享不受故障影响的前置计算。闭腔单频 07 和扫频首个双口包均独立运行单包入口，与同机批量保存的主要数组逐值相同。

## 3　分布式重放与盲法

完整脚本从存档的 V8 带噪波、原长解、P4 已存端点、先验粗细波、闭腔父包、P8 训练前缀及各自测量版本出发。它不重新模拟已经拥有的母波。初轮粗细差矩来自 12 件独立先验。`prior_replay.py` 在独立临时目录重做逐材料留一，每次同物体四频全部排除。两个网格均重得收缩率 0.9，见[144 个折与候选组合](results/prior_cv.csv)。开发冷启动用先验中的 0、3、8 号，严格在测试六件之外。热噪 18³ 负对照另用 100–111 号新种子。频域按对象、故障位置和重复编号作配对。每个分支都保留同一数据下的原基线。

实际分开调度时，`stage.py` 的 `a`、`dev`、`codes`、`source` 为在线文件白名单。脚本会将项目相对路径原样存到工作目录下的同名 tar.gz。只传任务需要的子集。第一组允许读取已发表原测量先导，以做反事实。本轮冷启拟合只用合法训练波。三维故障组需先封存码层预测。评分库保留在另一端。不同分支不要往同一结果文件重复写。每条新求解写完原子改名，已存在的完整端点可按索引跳过。保存的原始测量、原材料端点和磁盘中历史测试真值均不覆盖。

|部分|原实际命令主体|计算内容与阵列|
|---|---|---|
|先导|`spectrum.py 12 16` 与 `a1.py 12`、`a1.py 16`|24 次局部方向分解，三种已存材料各自重预测五频，L4 / T4|
|有限路径|`integrate.py 12,8 16,8`|按先导奇异方向积分，CPU 计算，若误差超过冻结上限补做 16 点|
|开发|`develop.py 0` 后 `extra.py 0 3 8`|首个开发反例和两视图四臂，L4|
|A 主成像|`image_run.py 12,0,12,mid,tilt,fine,lift 16,0,12,mid,tilt,fine,lift`|L4，先做 cool，后四种物理臂，另保存主解重投影读出|
|原波判别|`engine.py audit`|两套原阵列的切换训练波，12 份均无改动|
|闭腔|`b/run_b.sh full`|[22 份父件、生成、线上与独立评分](b/REPRODUCE_ZH.md)|
|码域|`codes/run.sh full` 后 `stage.py codes`|[错档匿名化、先导、模型证据与波形检验](codes/REPRODUCE_ZH.md)|
|C 材料|`image_run.py 0,0,36,mid` 及 `reference.py`|T4，36 个匿名包，原表和修正表两条路径及传统热噪对照|
|热噪试验|`nulls.py acquire 100 112` 后 `nulls.py invert 100 112`|L4 的 CPU 进程，12 件新样本，采集和拟合分开|
|三臂|`freq/run.sh full`|[输入、前端、九种估计器、复波重建](freq/REPRODUCE_ZH.md)|
|弱相跳|`limits.py prepare fit score`|[冻结门限下的额外识别压力](LOW_PHASE_ZH.md)|

A 的索引每件先理想后切换，起始包括、结束不含。C 的 `n=0` 是匿名模式，网格由协议固定为 12³ 报告。`cpu_jobs.py` 是独立 CPU 任务的可选分组入口，`single.py` 启动两个单包自检。上层脚本见 [reproduce.sh](reproduce.sh) 和 [输入清单](bundle.py)。

## 4　读取数组与核算

- [母观测 ID](results/parent_a.csv)、[闭腔](b/b_observations.csv)、[错档](codes/observations.csv)、[扫频](freq/results/views.csv) 标明母观测、编号和用途。新负对照 ID 以 `p4v2_z100_18_nominal` 至 `p4v2_z111_18_nominal` 登记。共用原材料的两组网格、阵列、噪声、前缀、重复和预算都不能另计独立对象。
- `.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/image` 存 `键_处理_求解臂.npz`。`x` 为实际参数网格，`S` 是四频各 18×16 端口传递，`S5` 为带外，`h1` 是 4×24×2×4，`h2` 是 24×4×4。`reused` 指同一观测返回逐值相同的对照。`trace` 逐行记录频数、本阶段评价号、线搜索号、实际目标、按输入尺度归一的训练 RMS、先验、最大场缺陷、接受标志、步长、投影梯度和累计秒数。每段首行是已验初态。
- `cost` 顺序为场计算经过时间、16 驱动场求解数、右端项算子应用数、最大相对缺陷和场 GPU 时间。`prediction_cost` 单列额外第五频。`peak` 是本进程 PyTorch 峰值。谱与积分还用两路开路探头驱动求导，墙钟已计入，右端次数不与材料反演合并。时间不含传输、排队与写盘。`resources.csv` 按已有解共享计新增费用，没有把多臂共享冷启动重复相加。
- [全波资源与停因](results/resources.csv) · [闭腔设备](b/b_cost.json) · [错档前端](codes/costs.csv) · [扫频](freq/results/runtime.csv)。算力空闲程度、后端和 Python 版本影响实际耗时。历史母入口与当前同波重放的差异见 [B 复核](b/b_parent_check.csv)。
- [check.py](check.py) 直接解 16 口闭合线性系统，复核未见波和训练残差。另从 252 个闭腔解与扫频导纳、外载数组独立重算主要指标。结论以原始工作量合同为准，未收敛、错误分支和误检均保留。


原 V8 长预算解的历史墙钟由输入文件的 pilot_wall 携带，12³ 两种阵列分别为 525.77、265.25 秒，16³ 分别为 164.60、138.49 秒，均为六件中位，前者 CPU，后者 M4 MPS。计时范围及硬件不一致，见[原报告](../port_maxwell_highres_3d_benchmark_20261211/REPORT_ZH.md)。未将这些历史成本记作本轮开销。A 的固定材料重读出，12³ 在 L4，16³ 在 T4，谱在 L4。6³ 上分别与原 CPU 场、材料导数、探头导数和中心差商比较，配点和 Galerkin 的最大相对差分别不超过 1.61×10⁻⁷、4.83×10⁻⁷、4.50×10⁻⁷ 和 2.64×10⁻⁴，见 [a1.py](a1.py) 与[微分检查](results/field_comparison.csv)。

## 5　追加实验与接口差异

**主结果保持原样。** [额外细化](REFINE_ZH.md)在旧 A 已评分后指定，是独立的补充列。主入口默认到中间网格为止。如需复算追加的一层，在上面的自由空间命令后加 `--refine`。它只读取当前估计的训练残差和本次给定的训练波。判断使用 `train_rms` 与 `cutoff`，返回的 `trigger` 为实际触发，`source_rms` 记录判断前的量，`m` 是最终求解分辨率。未触发时不再调用场求解器。此参数不适用于闭腔或三臂。

|补充作业|输入及入口|输出及核验|
|---|---|---|
|A 逐件|`refine.py A`，L4，每组同时跑追加与续算|`refine/n*_base_{adapt,repeat}.npz`，`score_pass.py A`|
|Z 保护|`refine.py Z`，已有匹配控制|`refine/z*`，`score_pass.py Z`，比较检测本身及整个追加策略的风险|
|C 逐件|`refine.py C`，T4，名义表和自动判别分开|`refine/c*`，`score_pass.py C`，其触发可因端接而不同|
|全波条件重测|`readout.py`，读取已封存的预测|`A_readout.csv` 与 `C_readout.csv`，统计的是重测而非新样本|
|六个新体模|`fresh.py acquire` 再 `fresh.py fit`，L4|`fresh/packets` 为匿名输入，`fresh/vault` 为生成波和真值，`fresh_score.py` 先封存后计算|

附加脚本均位于研究目录，命令用同一 Python 解释器执行。全部计算已计入 `full` 与 `resume`，各评分包含在 `replay` 和 `arrays`。配对列 `*_wtl` 为胜/平/负。`triple` 比较材料、H1 和 H2，`joint4` 再要求 IoU 同向。`*_loss_change` 负数为改善，IoU 已经换符号。`joint.py` 在每件内求跨条件交集。使用 `score_pass.py` 时，若需要重建某个 Z 在线包，用 `nulls.py invert` 指定含该编号的左闭右开范围，已存在的场结果会跳过。`fresh` 的求解程序自行将合法包和训练端触点判断合并，额外中间文件可以重建。

早期加密试跑在调用第五频读出时少传显式字段，未生成任何端点。修复后按同一设计重启。上游作业因实际设备负载发生过接续，详见 [B 调度](b/DISPATCH_ZH.md)。单包接口核对中，T4 重跑四码故障包 000 与同机批量 `x,S,h1,h2` 最大逐值差均为 0。T4 重跑首个 12³ 理想口，与 L4 存档对应四项最大绝对差为 1.2255×10⁻⁴、1.1241×10⁻⁷、3.6504×10⁻⁸ 和 8.6754×10⁻⁸。差值为无量纲材料或复波原量。追加路径又在 L4 的独立目录用可选参数运行 12³ 理想口，修正了原日志对输出目录位置的依赖，材料、端口和留出与该机批量结果逐值一致。见 [自由空间交叉调用](results/api.csv)。改表触发的追加入口又在 L4 独立重跑 300 号，与同机批量的四项数组逐值一致。闭腔与三臂的单包核验使用当时接口版本，追加的自由空间开关不改变其调用路径。

**资料定位。** 七组观测的 288 个 ID 见[总手册观测表](../experiment_handbook/OBSERVATIONS.csv)，以 `p4v2_` 为数据族前缀。含沿用母波的 24 个重放 ID、12 个匹配热噪控制、36 份三维错档及控制、18 个闭腔采集、120 份三臂观测、48 份同包相跳扫描、12 个迁移验证视图、6 份另批四码观测和仅用于生成的 12 份底波。每条扫描的 11 级角度、内频格和符号见 [limits.csv](results/limits.csv)。[重现脚本](reproduce.sh) 以归档的 V8 与第一轮波为起点。它不依赖用户的 SSH、Colab 会话、登录凭据或任何本机私有路径。Release 中 `.artifacts` 下的本轮数据包括所有离线标签，仅供生成、核验和评分。独立使用在线算法时只给单包示例中所列的少量文件。

[追加全波结果](results/refine_A.csv) · [错档补充](results/refine_C.csv) · [新体模配对表](results/fresh_pairs.csv) · [新体模体积](figures/fresh_volumes_12.svg) · [交互切片](viewer.html)


## 6　端接修复和计算量的交互作用

在 [补充设计](BUDGET_ZH.md)里，允许两个处理分支共享已经算过的同一组预测。对原三维 36 份匿名包执行 `budget.py`，保留原 `image/*_mid.npz`，当原终点已经在 23³ 时复用其对应的 `refine` 解。只有缺少的终点才做新全波求解。`image/c*_fixed23.npz` 包含原 18³ 用于决定是否追加的残差及其布尔判据 `discrepancy`。这些对照固定追加，不用真值选择。输出中的 `saved` 表示复用已有计算，`cumulative` 按独立调用时会付出的代价计算，`resources.csv` 则只计入新增工作。

300–305 号单列。`new_codes.py acquire` 在 `four/vault` 留存生成真值与故障表，`four/packets` 留存配对生成时使用的底波，`four/observed` 只含受损波与热噪标尺。`new_codes.py fit` 从 `observed` 和公开设计文件出发，不接收干净波。同一材料的原表与校正表使用相同的初值与停止规则。`score_budget.py old new` 对两组分别封存和评分。`contact_trial.py` 在隔离目录逐包重跑第一个新件。`--contact-refine` 只适用于 12³ 切换阵列，它对检出错档或偏差超标的观测追加一层。该开关属于补充试验，未写入默认主方法。

|表|如何读|
|---|---|
|[旧组](results/budget_endpoints.csv)与[独立四码](results/four_endpoints.csv)的全部物理端点|`heat` 是传统系统。`base` 与 `auto` 使用名义表或检测器结果。`cool`、`mid`、`fixed23` 依次为 12³、18³、23³|
|[旧组路线](results/budget_choices.csv)和[新组路线](results/four_choices.csv)|`correct` 为中网修正，`gate` 为训练偏差判据，`alert_gate` 为改表与偏差判据的并集。`plain23` 和 `correct23` 都固定完成 23³ 求解|
|[分解](results/interaction.csv)、[旧组收益](results/budget_gains.csv)、[新组收益](results/four_gains.csv)|这里每项正数都指改善。`pattern` 中 T 后两位依次为名义表、自动表的原偏差触发。`T10` 意味着只有名义表触发。三维支撑按同一 0.30 阈值计算交并比。配对风险仍见 [旧组](results/budget_pairs.csv)和[新组](results/four_pairs.csv)|
|[独立四码判断](results/four_detector.csv)|`tp`、`fp` 按坏码位置统计，`exact` 还要求整行 12 个开关值全对，`correct_all` 要求整个表均正确|

[新件同色标切片](figures/four_slices_12.svg) · [三维支撑](figures/four_volumes_12.svg) · [预算与收益](figures/budget.svg)


## 7　复算范围与留存

本轮从显式列举的父观测、解、源文件与评分真值建立隔离目录，运行 `reproduce.sh replay` 通过。重新合成 300 个主估计的 H1/H2、检查 252 个闭腔终点、120 份宽带扫频、全部追加终点和四个自由空间接口调用。生成的交互页有 72 种物体与观测组合。另在没有本轮估计的目录跑通父数据准备、闭腔输入隔离与新入口导入。全波求解实际按设备分组执行。未将所有云端作业再次串行为单条 `full` 命令，跨设备结果可能有别。

Release 的根目录保留生成和复算所需文件，`bundle.py` 给出父数据与本轮归档的相对路径。工作区的 `.artifacts` 亦保留原始数值端点、观测、无噪参考、失败解和成本。可重建的传输包、云端专属暂存、隔离复算副本和制图缓存不属于复算依赖。
