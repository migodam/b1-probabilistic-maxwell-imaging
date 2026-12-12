# 有效极化率先验的实测复验与交接

[中文报告](REPORT_ZH.md) · [预注册](FREEZE_ZH.md) · [冻结记录](freeze.json) · [推导](THEORY_ZH.md) · [数值白名单](manifest.txt)

## 不接触原始波也能复核什么

[recheck.py](recheck.py) 只依赖 Python 标准库，从本目录公开表重建每件每轮资格，按原计划检查截止时刻、共同序号、分段时长、两实物严格判定、旧 B 差值及 p 与 χ 的峰值转换。它只重建表间关系，不能替代测量来源审计与全波残差审核。

```sh
python3 -B recheck.py
```

读表可从以下材料进入。

|要核查的问题|文件|
|:--|:--|
|两轮三项严格判据|[主端点](primary_compare.csv)、[汇总](clock_result.json)、[批次计时](batch.csv)|
|每一受理状态何时可用|[逐步波误差](state_scores.csv)、[各臂共同步数](fixed_steps.csv)、[两台实例共同前缀](prefix_checks.csv)|
|同一时刻的材料与当时已有的预测|[四个时刻](fixed_time.csv)、[区间](intervals.csv)、[持续时间](duration.csv)、[末端差值分解](endpoint_changes.csv)|
|强峰变化与既有 χ 坐标 B|[逐提议诊断](prior_candidates.csv)、[旧 B 主时钟](historical_B.csv)、[旧 B 同序号](historical_B_steps.csv)|
|是否真实模拟了 p 变换和局部平滑|[无测量独立核验](check_map.py)、[回执](map_check.json)|

实验首先比较正序和逆序各自独立产生的 C、B、D，随后并列此前两个批次的旧 B。`forward` 是先 target-01 C、B、D，再 target-03 D、B、C。`reverse` 将六个任务完全逆序。`prefix_checks.csv` 中 first 表示本次正序，repeat 表示本次逆序，未拿旧 B 当成本次正序。旧 B 的对应参照为[首次严格复演](../fresnel_strict/REPORT_ZH.md)及[反序复演](../fresnel_clock/REPORT_ZH.md)。两者均已曝光。旧 B 的共同状态查自[已发逐状态表](../fresnel_clock/state_scores.csv)，保留每个读出的来源标记。

## 原始数据、预测与隔离

Institut Fresnel 的 `fresnel3d_TwoCubes_iop_processed` 和 `fresnel3d_CubeSpheres_iop_processed` 是两件已公开实物。原作者、官方处理及文件来源见[原始交接](../fresnel_strict/HANDOFF_ZH.md)。本地离线测量使用 IOP 处理列，不能用 total 减 incident 代换。首个阶段完全隔离真实留出测量和材料标签。两台专用 CPU 的线上数据各自仅有以下六件。

- 两个匿名同极化 PP 拟合包，频率 4.00 至 7.25 GHz、间隔 250 MHz、剔除 5.25 GHz，分别 28,107 和 28,081 个复数。
- 两个只含物理设计键的预测几何包，每包 45,927 键，没有目标的观测值或材料。
- 独立 TwoSpheres 仪器常量及数据视图名，各一份。未共享目标场、历史材料或校准之外的预测。

[分包脚本](pack.py) 依次调用[既有时钟分包](../fresnel_clock/pack.py)和[原始白名单](../fresnel/packet.py)。最后核准 13 个包成员，除上述六件仅含 [localfield.py](localfield.py)、[受理状态读出](../fresnel_clock/replay.py)、[严格求解器](../fresnel_strict/solver.py)、[双网格物理](../fresnel/pair.py)、[原坐标网络](../implicit.py)、[三维核](../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py) 与[仪器映射](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)。禁止向远端传递官方文件、旧结果、任何目标材料、实测 TP 或带外测量、评分代码。

每台机器从空目录启动。两臂先验分别通过原程序调用的工厂替换，C 原样执行。两次运行均从 PP 校准与输入读取之前开始计时，粗网时限为 45 秒，198 秒前最后一次合格的 24³ 受理状态冻结。三频主预测全部写完并同步后停表，每条臂 210 秒。拟合中途未完成的成本不退回，备用时钟不能继续优化。首个反序启动指令因连接中断未投递，确认该专用会话中目录、进程和收据都不存在后，在同实例启动一次。两台机器各自只运行了一个正式批次，无择机重跑。

每批有三层不可相互替代的预测。

1. `primary_sealed.json` 记录六个预算内选定的材料序号、独立时钟和资格。`primary.npz` 是唯一的三频主波来源。过时必须记不合格。
2. `all_sealed.json` 在主端点 17 频复算与三臂共同序号的额外 TP 读出后写入。`heldNN.npz` 的三频 TP 只用来核对独立重放；其余设计组用于离线副指标。`common.npz` 仅在共同序号早于主终点时存在。
3. `clock_sealed.json` 记录每臂每个已经通过 13 频原方程审核的非空气 24³ 状态。已有主波或共同步数波直接引用，其余 `tpNN.npz` 只在此阶段用冻结的原读出函数计算。额外费用单列。`localfield.json` 记录运行顺序与坐标设置。

先用 [qualify.py](qualify.py) 逐层审计两批的 12 条臂、时间、物理键、原式、受理状态及先验调用。[score_localfield.py](score_localfield.py) 通过这一整批检查后才导入[原始配对评分器](../fresnel_strict/score.py)。没有任何真实评分进入云端。两台独占 CPU 的正式结果取回后，逐批核对归档并释放会话。两台均已释放。此次白名单共 224 件、123,555,408 字节。传输包与归档逐项比过，在线包与原合法输入及源码逐项比过。据此回收了本轮副本、传输缓存和临时文件共 58,764,737 字节。未经许可的原始实测值、私有输入包、认证文件、连接信息和传输缓存都在数值白名单之外。

## 从封存预测重新评分

需已获授权的 IOP 数据、上一轮公开 CSV 与两个数值目录。项目根目录下，W 为本次复算包恢复后的根，必须含 `forward/` 和 `reverse/`。V 默认是 `.artifacts/port_maxwell_gpu_fresnel_20261207`。下列命令把复算表与图写到单独目录，使用 Python 3.10 以上、NumPy、SciPy、CPU PyTorch、Matplotlib 和中文字体。实际版本见[实例记录](clock_result.json)。

```sh
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
S="$U/fresnel_localfield"
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
W="$J/fresnel_localfield"
V=.artifacts/port_maxwell_gpu_fresnel_20261207
R="$J/fresnel_localfield_recheck"
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R"
"$PY" -B "$S/check_map.py" --out "$R/map_check.json"
"$PY" -B "$S/qualify.py" --work "$W" --manifest "$R/manifest.txt"
"$PY" -B "$S/score_localfield.py" --work "$W" --vault "$V" --out "$R"
"$PY" -B "$S/recheck.py" --tables "$R"
"$PY" -B "$S/figures_localfield.py" --out "$R"
```

[完整白名单](manifest.txt)每行相对于 W。正逆批次目录也各自有一份子清单，相对本批根目录。每批 `result.json` 的 files 来自旧评分器，仅覆盖该批主结果和第二层诊断。总表[批次成本](batch.csv)和顶层白名单额外包含 `localfield.json`、第三层及其补充读出，打包使用顶层清单。

[制图入口](figures_localfield.py)调用[严格复演的绘图程序](../fresnel_strict/figures.py)，统一正逆序和两件实物的切片色标，再输出时钟矩阵、受理轨迹和旧 B 对照。放大图 [cutoff.png](cutoff.png) 专门解释本批逆序 CubeSpheres 最后一秒发生的排名变化。重新运行产生的新轨迹可能没有该现象。重新作图时请使用空目录，以免误读上次的图件。

## 重新启动两次真实测量反演

重跑的墙钟会改变最终受理序号。仅核对已有结论时直接按上一节复算。若要另做实物实验，限授权环境，另开两台空白独占 CPU，原有端点不得覆盖。给每台机器一份相同的私有在线包。P 为隔离的传输目录。

```sh
P="$R/private"
mkdir -p "$P"
"$PY" -B "$S/pack.py" "$P/input.zip"
```

分别把输入包解到各自的 `/content/lf`。第一台 ORDER 取 forward，第二台取 reverse。在该目录各执行一次以下命令。正常结束并出现 `CLOCK SEALED` 后，才将只负责枚举结果的 [collect.py](collect.py) 送到各自 `/content/collect.py` 运行。

```sh
cd /content/lf
python -u -B research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_localfield/localfield.py \
  --order "$ORDER" --work sealed --online online > run.log 2>&1
python -B /content/collect.py
```

每台生成 `/content/lf_output.zip`，分别保存为 P 下的 `forward.zip` 和 `reverse.zip`。回到本地，以空的 W2 为新归档目录。核对完成后释放本人新建的两个实例。新数据从上节复算入口开始处理，将 W 指向 W2，并另取独立的 R。

```sh
W2="$J/fresnel_localfield_replayed"
for order in forward reverse; do
  "$PY" -B "$S/receive.py" "$P/$order.zip" --work "$W2" --order "$order"
done
"$PY" -B "$S/qualify.py" --work "$W2" --manifest "$R/replay_manifest.txt"
```

## 计时与诊断字段

序号 0 为空气，1 为低频续推种子，更新次数满足 `fine_updates` 的定义，排除空气和种子。`common_within` 为同机三臂共同受理的最大序号，`common_across` 为同实物两次共六臂共同受理的最大序号。原 `primary_s` 记录主波写出；`accepted_s` 只记录材料受理。`primary_on_disk` 才表示指定时钟已经写出主波。四个固定时刻的误差作为材料诊断，不能替代 210 秒主结果。

每个状态都有本机真实读出。为兼容旧版统计程序，`same_state_reference_tp` 留空，`duration.csv` 里的 `own_wave_only` 和 `include_identical_state_readout` 数值应相同，不能重复计数。分段时长按受理时刻的并集划分，左闭右开，止于 198 秒；每段都使用当时已完成的最新材料。时长占比不能解释为新实物上的获胜概率。

`prior_candidates.csv` 记录所有真正运行先验的尝试，包括被拒绝或审核未完成者。候选峰值与生成器输出峰值都在切线过滤、工作集截取和再投影之前。`state_scores.csv` 的 peak 则是正式受理材料的峰值。`historical_B.csv` 对比前后批次各自的主终点。`historical_B_steps.csv` 比较同一受理序号，`matched_at_limit` 标出两者最大公共值。后两表的旧 B 来自已公开的不同会话，不能替代本轮同机 C、D。
