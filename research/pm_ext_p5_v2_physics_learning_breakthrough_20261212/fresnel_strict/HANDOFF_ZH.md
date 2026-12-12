# 严格计时复演的复现与存档

[复演报告](REPORT_ZH.md) · [事前合同](FREEZE_ZH.md) · [数学说明](THEORY_ZH.md) · [数值文件白名单](manifest.txt)

## 数据分离

使用已经公开的两个实物。这里是对已曝光组的再比较。官方处理版及键的定义见 [Geffrin 与 Sabouroux 的 IOP 论文](https://doi.org/10.1088/0266-5611/25/2/024001) 和[数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data)。完整观测 ID 是 `fresnel3d_TwoCubes_iop_processed` 和 `fresnel3d_CubeSpheres_iop_processed`。发布者已完成漂移和参考球处理，标准仪器由独立 TwoSpheres 数据确定。目标上仅用拟合频带的同极化 PP，本次留出测量和目标几何标注均不得用于在线选择。

从原始八个实测文件分包、恢复标准仪器和核算数据口径的命令见[上一批次的复算说明](../fresnel/HANDOFF_ZH.md)。计算机上已有对应合法分包时可直接运行。若在新目录重新建库，设该原始数据根为 VAULT。求解器加 `--online "$VAULT/online"`，评分器加 `--vault "$VAULT"`。拟合包和原始测量不在公共预测归档中。

## 运行次序

项目根下需要 Python 3.10 或更高、NumPy、SciPy、CPU PyTorch 和含 AsinhNorm 的 Matplotlib。正式求解器运行于 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3 和 PyTorch 2.14.1+cpu，见 device.json。保留既有 [DBIM–LM 主体](../fresnel/pair.py)、[隐式坐标场](../implicit.py)、[仪器和探头](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)、[原方程核](../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py)、[历史评分器](../../port_maxwell_full_audit_remediation_20261211/d_fresnel_audit.py) 和 [T4 原始表](../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。画图共用[已发布等值面函数](../fresnel/figures.py)。

下列命令在原树的独立 CPU 环境中执行。W 指向空的实验目录。若使用已下载的正式数值包，W 直接指向解压恢复后的 `fresnel_strict` 根目录，省去 solver 那一行，已有的 run.log 必须保留。R 指向新的汇总输出。

```bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
S="$U/fresnel_strict"
W=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_strict_replay
R="$W/report"
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W" "$R"
"$PY" -B -u "$S/solver.py" --work "$W" > "$W/run.log" 2>&1
"$PY" -B "$S/audit.py" --work "$W"
"$PY" -B "$S/score.py" --work "$W" --out "$R"
"$PY" -B "$S/figures.py" --out "$R"
```

[check_prior.py](check_prior.py) 独立验证固定平滑公式，用解析合成场及单独枚举的 27 邻域与实现对照。执行后将结果写到本脚本同目录的 [prior_check.json](prior_check.json)，不接触测量。

### 独立 CPU 运行方式

本次从新建、独占的 Colab CPU 会话运行。通过 [packet.py](packet.py) 以白名单导出只有拟合和几何键的在线包。仅可在具有相应数据处理权限的环境中传递。包里共 11 个文件，五个 Python 源文件、校准 JSON、观测视图文本、两个匿名拟合包及两个仅含键的预测设计。没有任何真实 TP、5.25 GHz 实测值、带外 PP 实测值、材料标签或评分代码。

```bash
"$PY" -B "$S/packet.py" "$W/online_private.zip"
```

在空白的运行目录解开私有在线包后执行以下命令，将日志与数值文件分开。该环境只需 NumPy、SciPy 与 CPU PyTorch。

```bash
mkdir -p sealed
python -B -u research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_strict/solver.py \
  --online online --work sealed > run.log 2>&1
```

回收时把 sealed 下成员连同 run.log 放在 W。完成设备端取回和完整性审核后释放该会话。评分端才需要本地留出测量和名义几何。评分代码从未交给在线工作进程。

## 如何复算时间和分数

1. [solver.py](solver.py) 固定 target-01 按 C、B、D 排列，target-03 按 D、B、C 排列。每臂建新时钟和独立状态，分别保存粗材料、每步 24³ 材料与拟合预测、选定材料、三频主波及 strict.json。文件名中的 step00 是空气，通常 step01 是由粗网延续而来的种子。step 序号和细网更新次数要分开看。入口遇到已存在的 strict.json 会跳过该臂，仅供同一冻结配置恢复。正式重新计时需要用新目录。
2. 单臂 strict.json 中的 fit_s 包括低频、细网装配、试探与审核。ready_s 加入拟合端点写出、对象释放等消耗。primary.total_s 与 total_s 由同一单调时钟取得，截止于三频 TP 的 primary.npz 原子替换、文件同步和设备同步完成。这里没有预先构造的目标场。操作系统分配、通用库导入、各臂之间的清理与主时钟结束后的元数据写入单列在每臂预算外。成本表中的 198 秒余量与 210 秒资格各自判断。
3. 全部六份主预测完成后才写 primary_sealed.json。随后对每个主端点从材料重解 17 个频率的全部留出设计键，单独保存 heldNN.npz。较早共同序号与主终点不同时再单独保存 common.npz。与主终点相同时共用 primary.npz，不重复计费。diagnostic.json 和 all_sealed.json 记录补充成本和封存顺序。任何未纳入主时钟的读出都不允许改变主选择。
4. [audit.py](audit.py) 只读取设备、收据和预测，对六臂完整性、配对、时钟、掩码、每步约束、轨迹和原方程门槛进行核查。加 `--list` 即可由已保存状态生成[发布白名单](manifest.txt)。[score.py](score.py) 在核查通过后才访问实测文件，按频率、发射方位、发射极角、接收方位和极化联合键评分。带外 TP 只从预算内主文件读出。其余设计组来自额外重解。迟到文件只保留诊断价值。
5. [结果总表](summary.csv) 中 primary 记录主终点。common 记录三臂在同一个细网接纳序号的补充诊断，没有资格代替主终点。完整分频与实物分数见 [waves.csv](waves.csv) 和 [material.csv](material.csv)。[配对比较](paired.csv) 中正的 difference_pp 代表 candidate 比 reference 低多少个百分点。每次去掉一个方向或一频的记录见 [blocks.csv](blocks.csv)，同轨迹序号的材料与波差见 [matched.csv](matched.csv)。
6. [正式成本](costs.csv)、[计时内分频](timed_tones.csv)、[全部接纳](accepted.csv)、[每次试探](attempts.csv)、[达标判定](gates.csv)、[批次时钟](result.json) 和[三维材料](maps.npz) 可独立读取。三维数组按 x、y、z 排列，reference 为名义材料，C、D、B 为相应入选材料，common 为相同更新次数的诊断，idx 和 mm 为切面索引与物理坐标。

7. [figures.py](figures.py) 在绘图时按共同更新次数和主终点的 TP 复残差计算 [effects.csv](effects.csv)。其中 gain_pp 是主终点的优势，matched_gain_pp 是共同步数时的优势，其余两列改变值的差恰好补齐总优势。末两列按幅值与加权相位拆分归一化平方误差，数值保留原单位。此表与 [progress.png](progress.png) 都是解封后对既有端点作的解释，无额外求解或选择。
8. [compare_replay.py](compare_replay.py) 为可选的跨轮检查。它只读取已存的历史与本次同序号材料和拟合预测，输出 [prior_replay.csv](prior_replay.csv)。先解压[上轮归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212)恢复旧 fresnel 目录，再执行下列命令。

```bash
PREVIOUS=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel
"$PY" -B "$S/compare_replay.py" --work "$W" --earlier "$PREVIOUS" --table "$R/prior_replay.csv"
```

## 数值归档的边界

数值根目录只收集 [manifest.txt](manifest.txt) 逐行列出的相对路径。设备、两级封存记录、公开计算日志、六臂主估计和诊断复波均在其中。私有输入包、传输缓存、会话配置、临时会话日志、实测文件和连接信息全部排除。跨设备重跑时 LU 和 CG 的舍入、硬时限内可完成的试探数量都可能变化，必须重跑整组才能比较。
