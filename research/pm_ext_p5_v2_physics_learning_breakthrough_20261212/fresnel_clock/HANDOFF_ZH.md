# 反序独占 CPU 复演的复现与数据边界

[事前约定](FREEZE_ZH.md) · [冻结记录](freeze.json) · [报告](REPORT_ZH.md) · [数值白名单](manifest.txt) · [第一次严格复演](../fresnel_strict/HANDOFF_ZH.md)

## 两条复算路径

如果只想核对排序、时钟窗口和差值分解，下载本目录八个 CSV 和一个 JSON，配合 [recheck.py](recheck.py) 使用。此步骤只依赖 Python 标准库。所需文件为 [逐状态表](state_scores.csv)、[同状态核验](prefix_checks.csv)、[主终点对照](primary_compare.csv)、[固定更新数](fixed_steps.csv)、[固定时刻](fixed_time.csv)、[状态区间](intervals.csv)、[时间占比](duration.csv)、[端点差分解](endpoint_changes.csv) 与 [复验汇总](clock_result.json)。

```sh
python3 -B recheck.py
```

若要从真实复波重新评分，需要有权限使用实测原文件以及两次已封存的预测包。原始记录来自 Institut Fresnel。完整 ID 是 `fresnel3d_TwoCubes_iop_processed`、`fresnel3d_CubeSpheres_iop_processed`。数据口径和原始文件的获取方式见[原始实验交接](../fresnel_strict/HANDOFF_ZH.md)。输入限于真实仪器的官方处理版。不要用 total 减 incident 的版本替代。

在项目根下设置目录，W 和 V 分别指向本轮与首轮数值包根目录。R 独立写入复算表和图。原件按下列语义恢复目录，不要把复算脚本当作求解器发送给在线设备。

```sh
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
S="$U/fresnel_clock"
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
W="$J/fresnel_clock"
V="$J/fresnel_strict"
R="$J/fresnel_clock_recheck"
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R"
"$PY" -B "$S/seals.py" --work "$W" --manifest "$R/manifest.txt"
"$PY" -B "$S/compare.py" --work "$W" --previous "$V" --out "$R"
"$PY" -B "$S/recheck.py" --tables "$R"
"$PY" -B "$S/figures_clock.py" --out "$R"
"$PY" -B "$U/fresnel_strict/figures.py" --out "$R"
```

`compare.py` 默认从 `.artifacts/port_maxwell_gpu_fresnel_20261207` 读取有权限使用的实测文件。其他位置用 `--vault` 指定。环境需 Python 3.10 或更高、NumPy、SciPy、CPU PyTorch 和支持 AsinhNorm 的 Matplotlib。跨实例中文图需中文字体。严格读出与绘图复用[原求解入口](../fresnel_strict/solver.py)、[双网格原方程](../fresnel/pair.py)、[坐标先验](../implicit.py)、[严格计时与残差审计](../fresnel_strict/audit.py)、[同一逐通道评分器](../fresnel_strict/score.py)和[实物切面绘图](../fresnel_strict/figures.py)。

## 独立运行六臂

每次新实验证据需从全新的独占 CPU 环境和空目录开始。重放同一软件可产生不同的墙钟和截止序号，不能用另一次运行的较好终点替换本次任何一臂。既有预测只需执行上面的离线复算。

1. 在授权环境运行 [pack.py](pack.py)。它先调用[原白名单分包](../fresnel_strict/packet.py)，再附加 [replay.py](replay.py)。由此生成的私有包只有 12 个成员，含六个 Python 源文件、独立 TwoSpheres 仪器 JSON、视图标记、两个匿名拟合包和两个预测键包。拟合为 4.00–7.25 GHz、间隔 250 MHz、剔除 5.25 GHz 的 13 个同极化 PP 频点。预测键包只有物理坐标键。禁止发送任何目标材料、历史状态、真实 TP、5.25 GHz 及带外测量、评分脚本或认证文件。
2. 将此私有包传入新建的专用 CPU 环境，解压至空目录 `/content/fclock`。仅其中的 `online` 拟合输入和求解依赖对在线程序可见。在该目录执行所示 Python 命令。`replay.py` 只对原执行列表取逆序，然后调用原求解器的 main。首轮依次为 target-01 C、B、D 和 target-03 D、B、C，复演则依次为 target-03 C、B、D 和 target-01 D、B、C。
3. 仅在进程正常结束、日志出现 `CLOCK SEALED` 后运行 [collect.py](collect.py)。把它生成的 `/content/fclock_output.zip` 下载到隔离目录，用 [receive.py](receive.py) 解到新的本地目录。该程序逐项检查可接受路径、原式、两轮时钟与第三次封存的补充读出，核对完毕后才释放本次专属 CPU。公开范围由 [manifest.txt](manifest.txt) 列定，不能直接发布工作目录。

本地准备私有输入，P 指向不公开的传输目录。

```sh
P="$J/fresnel_clock_recheck/private"
mkdir -p "$P"
"$PY" -B "$S/pack.py" "$P/input.zip"
```

以下命令只用于新的专属 CPU，数据和程序均从允许的包解出。将结果打包脚本作为独立脚本运行。它仅读取预测、封存收据和本次日志。

```sh
cd /content/fclock
python -B -u research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_clock/replay.py \
  --online online --work sealed > run.log 2>&1
python -B /content/collect.py
```

回到本地，下载包放入 `P/output.zip`。W2 需为空。随后以上文离线复算命令中的 W 指向 W2，R 使用新的空输出目录。

```sh
W2="$J/fresnel_clock_replayed"
"$PY" -B "$S/receive.py" "$P/output.zip" --work "$W2" --manifest "$R/replayed_manifest.txt"
```

## 三级封存和计费口径

- `primary_sealed.json` 记录六个独立主端点。每臂在读合法输入与仪器前起算，从 12³ 起步，24³ 全 13 频物理审核。原拟合截止 198 秒，粗网 45 秒，末步预判和原方程门槛不变。三频共 6,561 个 TP 复数原子写入 `primary.npz` 并同步后停表。超过 210 秒即保留迟到记录并取消资格。
- `all_sealed.json` 由原脚本写出，覆盖 17 频的主材料复算和三臂共同已受理序号的 TP 读出。`common.npz` 只在较早端点不同于主终点时存在。原评分器对带外 TP 主分数只从 `primary.npz` 读取。
- `clock_sealed.json` 覆盖新实例全部非空气 24³ 受理序号的 TP 读出。已有主预测和共同预测直接引用，缺少的序号用冻结的 `primary_wave` 对已存材料另算，写为 `tpNN.npz`。补算不参与求解。补算的物理读出成本和资格分开记录。日志和设备信息随三层收据一起核对。
- [seals.py](seals.py) 先确认原始封存时序，再对第三层的序号、前缀、频点、极化、形状、有限性、波键和逐模式残差执行核查。对原审计器只临时反转执行顺序，并在退出时还原。核查通过后，[compare.py](compare.py) 才导入原离线评分器。`result.json` 的 files 只对应原两层，`clock_result.json` 的 all_files 含第三层。离线读出、传输与评分时间不进入 210 秒。

## 如何核对四种结果

[原主结果](summary.csv)与[逐频数据](waves.csv)完全由既有评分器给出。三频相对误差按复残差平方和先合并再开方，不能直接取单频百分数的算术平均。正差值一律表示对照误差高于 B，百分点差取未舍入值相减。首轮与复演分别记为 `first` 和 `repeat`。

1. [主比较](primary_compare.csv)只有每件每轮的真正主端点。每臂的 `primary_s` 是主预测落盘耗时，`all_eligible` 表示同件三个主臂全合格。`passes_CD` 还要求 B 对 C、D 严格取胜，`passes_CDT4` 再要求 B 严格优于[历史异机 T4 续推](../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。T4 的名义 210 秒是拟合预算，仅作误差参照。
2. [共同步数](fixed_steps.csv)覆盖同轮三臂的全部公共受理序号。`common_within` 标记本轮最大共同序号，`common_across` 标记本件两轮六条轨迹的最大共同序号。`step` 是含种子的受理序号，`fine_updates` 排除空气与种子。[端点分解](endpoint_changes.csv)用相同序号的差值加上对照后续的误差变化量，再减去 B 后续的误差变化量，复原最终差值。`choice=within` 和 `choice=across` 两种情况独立列示。
3. [四个固定时刻](fixed_time.csv)按日志时钟选择此刻已经受理的材料。`primary_on_disk` 要求该状态的主波当时也已正式写完，只有这时 `tp_on_disk` 才有值。`own_tp` 表示该实例自身的主波或离线诊断波。`same_state_reference_tp` 单独记首实例当时无波、现有另一个实例中同件同臂同序号材料逐位一致并且校准和测量键相同的补充预测。不能作为首轮曾按时落盘的证据。没有逐位匹配且没有原波则留空。`diagnostic_tp` 汇集这两类可核实的材料预测。无论何种情况，原始缺失栏和波形来源都保留。
4. [每段排序](intervals.csv)使用三臂受理事件时间并集，按左闭右开区间取最新状态。区间止于 198 秒，198 秒单点及主波落盘时间另列。[时长统计](duration.csv)将三臂齐全的区间长度相加作为分母，分别记录仅用原实例波和允许逐位同材料读出时的覆盖。每个区间是一次求解轨迹的一部分，不能作为独立试验。两个时长比也不能当作对新物体的获胜概率。

[同序号比较](prefix_checks.csv)检查所有重叠序号的 24³ 材料和拟合同极化复波字节。两个实例对同一材料都保有 TP 时，额外核对 TP 预测的逐字节一致性与误差。缺少读出不能用相邻序号、另一算法、最接近的材料或拟合误差代替。`state_scores.csv` 的 `source` 为 `primary`（预算内或迟到的真正主波）、`common`（原共同步数补算）、`post`（新增加的受理状态补算）、`same_state_repeat`（另一实例完全相同状态的单独参照）或 `unavailable`。补算时长只在实际运行它的实例计一次。

[每臂成本](costs.csv)、[逐次受理](accepted.csv)、[试探及中断](attempts.csv)、[带外写出计时](timed_tones.csv)、[完整判据](gates.csv)、[逐轴差异](blocks.csv)、[任意加性和增益扰动半径](paired.csv)、[名义材料](material.csv)、[臂间同序号差](matched.csv)保持原评分器字段。名义几何只服务离线比较。参照计算、附加读出和不同实例均不构成新实物。

## 数据与发布

[发布白名单](manifest.txt)相对于新实例数值根目录。可公开的条目只有计算出的状态、预测、设计键、程序和计时证据，实测原波不在其内。私有传输包、会话缓存、授权或临时日志均不收录。图片只画合规的误差统计、名义几何和估计材料，不把官方实测复数放入网页。
