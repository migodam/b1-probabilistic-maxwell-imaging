# 第七轮 Fresnel 实测复演交接

[主要结论](REPORT_ZH.md) · [数学与适用范围](THEORY_ZH.md) · [事前合同](FREEZE_ZH.md) · [冻结时间与参数](freeze.json) · [原始预测白名单](manifest.txt)

## 复核入口

只核对已导出的数值结论时，不需要原始暗室测量。进入本目录执行下列命令。程序只使用 Python 标准库，从 CSV 重建每件每轮的 210 秒裁决、公共受理序号、四个时刻的可用状态、整段时长、历史门槛、投影证书摘要、分阶段矩变化、与上轮 B 的同序号比较、幅度变化以及占据率与过高幅度的误差分解。这个核对不会重解全波，也不替代原始数据授权和原方程审核。

```sh
python3 -B recheck.py
```

|问题|文件|
|:--|:--|
|主结果与历史门槛|[四组配对](primary_compare.csv)、[历史的 36 个严格主端点](historical_endpoints.csv)、[汇总](clock_result.json)|
|两代 B 在同一步能否改进|[对应端点和共同序号](round6_B.csv)、[所有可比序号](round6_steps.csv)|
|投影与后续步骤分别发生什么|[逐提议乘子与距离核验](moments.csv)、[逐阶段十个矩](drift.csv)、[合成核验](moment_checks.json)|
|三阶界能否在实际提议上复算|[时点与约定](PROBE_ZH.md)、[诊断代码](probe.py)、[逐提议复指数响应](plane_probe.csv)|
|同一步是否保住体积分数与真实 TP|[联合判据](joint_scores.csv)、[全部占据率](fraction_scores.csv)、[原始材料三维数组正序](forward/maps.npz)、[逆序](reverse/maps.npz)|
|幅度估计与实际接纳有何不同|[原始提议](prior_candidates.csv)、[校正前后](amplitude.csv)、[第一条提议对照](initial_pair.csv)|
|额外读出的物理进度与成本|[每个非空气状态](state_scores.csv)、[同序号](fixed_steps.csv)、[跨实例前缀](prefix_checks.csv)、[分批费用](batch.csv)|
|取同样秒数能得到什么|[四个时刻](fixed_time.csv)、[常值区间](intervals.csv)、[时长](duration.csv)、[端点变化](endpoint_changes.csv)|
|先前直接拟合 χ 的 B|[已曝光主时钟](historical_B.csv)、[公共序号](historical_B_steps.csv)|
|物理工作和未完成成本|[正序成本](forward/costs.csv)、[逆序成本](reverse/costs.csv)、[正序逐次尝试](forward/attempts.csv)、[逆序逐次尝试](reverse/attempts.csv)|
|额外极化、逐频和方向反例|[正序波表](forward/waves.csv)、[逆序波表](reverse/waves.csv)、[正序留组删除](forward/blocks.csv)、[逆序留组删除](reverse/blocks.csv)|

## 数据和历史边界

Institut Fresnel 3D 的 `fresnel3d_TwoCubes_iop_processed` 和 `fresnel3d_CubeSpheres_iop_processed` 只有两件实物。这是对已曝光测量的冻结复演。原作者、出版来源、官方处理与文件恢复见[首次严格实验交接](../fresnel_strict/HANDOFF_ZH.md)和[测量恢复](../fresnel/HANDOFF_ZH.md)。处理列为 IOP 官方列，不能用 total 减 incident 替代。拟合 PP 保留原始饱和及缺测掩码。正序先 target-01 的 C、B、D，再 target-03 的 D、B、C。逆序把这六条完全倒置。

[私有分包程序](pack.py)复用[原始输入白名单](../fresnel/packet.py)。每台只收到下面 15 个文件。

1. 4.00 至 7.25 GHz 每隔 0.25 GHz 且剔除 5.25 GHz 的两个匿名 PP 拟合包，分别 28,107 和 28,081 条复数。另有两个预测键包，每包 45,927 个纯几何键。另有独立 TwoSpheres 仪器读数校准常量及测量视图名，共六件。
2. [物理连接](moments.py)、[投影算法](polybox.py)、[上轮原始先验](../fresnel_trajectory/trajectory.py)、[逐状态读出](../fresnel_clock/replay.py)、[严格时钟](../fresnel_strict/solver.py)、[物理求解器](../fresnel/pair.py)、[原连续坐标网络](../implicit.py)、[三维核](../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py)及[测量约定](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)，共九份源文件。

严禁向云端发送目标材料、任何旧结果、名义目标几何、目标实测 TP、5.25 GHz 及带外测量、评分脚本和原始测量文件。两台机器独立串行运行，彼此不共享状态。每条臂均从空气重新装配。B 的每次网络拟合都重新初始化，从未使用跨目标权重。D 共用结点积分、幅度和投影，只去掉网络。C 用原程序的纯物理路径。正式预算从读取校准和输入前至写出同步后的末个计时点。共同序号等额外读出另计。

历史最优只比较[原 χ 正序](../fresnel_strict/REPORT_ZH.md)、[原 χ 逆序](../fresnel_clock/REPORT_ZH.md)、[有效极化率正逆序](../fresnel_localfield/REPORT_ZH.md)及[第六轮体积分数正逆序](../fresnel_trajectory/REPORT_ZH.md)已封存的严格 210 秒三臂主预测。每件共 18 个历史值，不能把较早的受理状态加入历史候选。另列[异机 T4 续推](../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。后者的 210 秒是名义拟合预算，不用于同机速度比较。

## 三级封存

每个实例单独完成三级封存，正逆实例都到第三级之后才能开始本地评分。

1. `primary_sealed.json` 记录同机六臂的主端点和时钟。合格必须在 198 秒内完成受理，在 210 秒内把 7.50、7.75、8.00 GHz 的全部 6,561 个 TP 预测写出并同步。`primary.npz` 是主评分的唯一波来源。
2. `all_sealed.json` 包括原 17 频扩展重放和本机三臂共同序号的额外读出。`heldNN.npz` 的三频 TP 子集仅核对重放。正式主结果不用这份数据替换。若共同序号早于末端，另有 `common.npz`。
3. `clock_sealed.json` 记录每臂每个已审核非空气 24³ 状态的三频复波，能引用前两层本机结果时直接引用，否则按原读出函数补算 `tpNN.npz`。不从测量或其他实例填补。`moments.json` 记录整机运行次序、结点核、幅度系数、十个单项式及投影算法的冻结数值设置。

[安全接收](receive.py)和[资格核验](qualify.py)检查封存、预测键、时间、原方程、提议和质量守恒。[离线主程序](score_moments.py)在全部封存检查通过后才导入[原评分器](../fresnel_strict/score.py)，由[体积分数评分](fraction_scoring.py)补充几何分解与历史门槛。[逐提议核验](moment_audit.py)从封存数组复算对偶证书、每一阶段的十矩和实际送审材料。[同序号对照](round6.py)只使用上轮已发布的状态表。正序和逆序各有一份 `manifest.txt`，路径相对本批次的根目录。打包以本页[总表](manifest.txt)为准，逐行相对下面 W 指向的数值目录。原评分器的 `result.json` 只计前两层名册。总表还包含第三层和本轮元数据。认证、实测值和传输缓存不入包。

## 从已有预测复算

需要项目源码、对应已授权 IOP 实测数据及上述六次曝光的公开表。Python 3.10 以上、NumPy、SciPy、CPU PyTorch、Matplotlib 和中文字体。正式实例版本见[设备记录](clock_result.json)。从项目根目录执行。W 为已有数值包根目录，应包含 `forward/` 和 `reverse/`。V 为实测数据根。R 为新的空目录，以免覆盖正式结果。

```sh
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
S="$U/fresnel_moments"
W="$J/fresnel_moments"
V=.artifacts/port_maxwell_gpu_fresnel_20261207
R="$J/fresnel_moments_recheck"
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R"
"$PY" -B "$S/check_moments.py" --out "$R/moment_checks.json"
"$PY" -B "$S/qualify.py" --work "$W" --manifest "$R/manifest.txt"
"$PY" -B "$S/score_moments.py" --work "$W" --vault "$V" --out "$R"
"$PY" -B "$S/recheck.py" --tables "$R"
"$PY" -B "$S/figures_moments.py" --out "$R"
```

[合成核验](check_moments.py)不读实物，检查秩亏约束的全盒面枚举、满秩内点、空支撑、三阶响应和切线滤波破坏矩的反例。[绘图](figures_moments.py)调用[严格实验模板](../fresnel_strict/figures.py)，对两件实物、两个顺序、所有方法的三切面使用相同线性色标和等值面阈值。只重画已有图件时，把最后一行的输出目录改为已经含评分表和重建数组的目录。

## 在两个独立实例重新运行

重跑会产生新的时钟和受理序号，因此检验本次结论应先用已封存预测复算。若确需另作两次实验，在授权环境准备专用在线包。P 仅供传输，严禁入公开归档。

```sh
P="$R/private"
mkdir -p "$P"
"$PY" -B "$S/pack.py" "$P/input.zip"
```

在两台空白专属 CPU 上各自将该包解压到 `/content/mo`。第一个实例的 ORDER 取 forward，另一个取 reverse。在各自目录执行一次。出现 `CLOCK SEALED` 后才把纯结果枚举程序 [collect.py](collect.py) 放到 `/content/collect.py` 执行。

```sh
cd /content/mo
python -u -B research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_moments/moments.py \
  --order "$ORDER" --work sealed --online online > run.log 2>&1
python -B /content/collect.py
```

两份 `/content/mo_output.zip` 分别保存为 P 下的 `forward.zip` 和 `reverse.zip`。使用空的 W2 接收后核验。逐台验证成功后释放本人新建的专用会话，不触碰其他会话。两轮归齐后将上节 W 改为 W2，另取一个新的汇总目录。

```sh
W2="$J/fresnel_moments_replayed"
for order in forward reverse; do
  "$PY" -B "$S/receive.py" "$P/$order.zip" --work "$W2" --order "$order"
done
"$PY" -B "$S/qualify.py" --work "$W2" --manifest "$R/replay_manifest.txt"
```

## 读表时易混淆的字段

- `primary` 为冻结的 210 秒主端点。`within` 取同机三臂最大公共受理序号。`across` 取同一实物两台机器六臂最大公共序号。`round6_B.csv` 是单独口径，其 `within` 取同一顺序下上一轮与本轮两条 B 的共同序号，`across` 取两代 B 各两个顺序共四条轨迹的共同序号。0 是空气，1 为受理的低频续推种子，`fine_updates` 排除这两项。
- `accepted_s` 是材料受理时刻，`primary_s` 是主波写完时刻，`primary_on_disk` 才表示指定时钟已写出主预测。完整三频读出必须通过资格审计。`duration.csv` 中两个兼容口径沿用旧程序，本轮都只用各自实例真实预测。切勿相加。`first` 和 `repeat` 在当前前缀检查里分别代表正序和逆序。
- `fraction_scores.csv` 以相同的名义占据率平方和为分母。`fraction2`、`over2`、`cross2` 加起来等于 `chi_rel` 的平方。`air_fraction2`、`interface_fraction2`、`interior_fraction2` 加起来等于 `fraction2`。`scale_loss2` 和 `orthogonal2` 分别是全局比例偏差与非比例误差的另一种正交分解。定义与导数见[体积分数说明](../fresnel_trajectory/THEORY_ZH.md)。
- `prior_candidates.csv` 记录所有原始体积分数生成器的实际调用，含被拒绝、部分审核和迟到者。`amplitude.csv` 中的幅度由 z 估计，生成器峰值取自守零阶矩后的 v，均先于本轮的十矩投影。正式受理的峰值和总量来自单独保存的物理状态。`initial_pair.csv` 只验证两臂首个提议的多项统计量，不能当作逐体素相同的证明。

- 数值包的 `target-0i/{B,D}/momentNN_j.npz` 对应 LM 方向 NN 和从零开始的尝试号 j。`z` 是物理候选，`fraction` 是上一轮方法的 v，`projected` 是本轮送入过滤的 y，`dual` 是十行原坐标乘子。完成过滤时另有 `filtered`、`trial`。两者之间的 `clipped` 按 [0,7] 在本地逐格重建。送审后是否被接受请看 `strict.json` 的对应记录。未受理也保留。方向号和受理序号是两个字段。
- `moments.csv` 的 `removed_ratio`、`retained_ratio` 分别取 ‖v−y‖/‖v−z‖、‖y−z‖/‖v−z‖。`drift.csv` 的 `delta_*` 都以同一次物理 z 为基准，除以 max(1,Σz)。`first` 为三维向量二范数，`second` 为对称矩阵 Frobenius 范数，`maximum` 为十行绝对值的最大值。`centroid_shift_mm` 与 `covariance_change_mm2` 则由各自总量正规化后还原为物理长度和面积。过滤后若有负格，质心仅表示有符号权重的代数中心。`stage_change` 记录相邻两阶段材料差，`displacement` 以 z 为基准。
- `round6_s` 是迁入的体积分数估计与生成时间，`projection_s` 是本轮十矩投影，`generator_s` 包括二者及缓存和统计，`save_s` 是额外记录数组的时间。前三者存在包含关系。保存时间和生成时间均已消耗 210 秒主时钟。`batch.csv` 另列主时钟之后的重放及逐状态额外预测。
- `clock_result.json` 中 `mechanism_guard_all` 汇总预注册的两项同序号 TP 检验。`mechanism_joint_all` 是保留的上轮体积分数与波形联合诊断，不用于替代本轮判据。`strict_all` 对应所有 210 秒硬门槛。
