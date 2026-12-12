# 第八轮 Fresnel 实测复演交接

[主要结论](REPORT_ZH.md) · [数学与适用范围](THEORY_ZH.md) · [事前合同](FREEZE_ZH.md) · [冻结时间与参数](freeze.json) · [原始预测白名单](manifest.txt)

## 复核入口

只核对公开结论时，不需要原始暗室测量。进入本目录执行下列命令。程序只使用 Python 标准库，从 CSV 重建每件每轮的 210 秒裁决、公共受理序号、四个时刻的可用状态、整段时长、历史门槛、PP 度量的内层损失、同网络的复波分解、提议总量、幅度变化以及占据率与过高幅度的误差分解。这个核对不会重解全波，也不替代原始数据授权和原方程审核。

```sh
python3 -B recheck.py
```

|问题|文件|
|:--|:--|
|主结果与历史门槛|[四组配对](primary_compare.csv)、[历史的 48 个严格主端点](historical_endpoints.csv)、[汇总](clock_result.json)|
|附加波损失的导数、费用与实际变化|[逐提议](metric.csv)、[65 个拟合状态](metric_steps.csv)、[每频复核](metric_tones.csv)、[独立小系统](transfer_check.json)|
|同一网络在相同进度下是否更准|[同机逐状态](same_network.csv)、[模长、相位及打平半径](network_waves.csv)、[第六轮 B 对照](round6_B.csv)、[第六轮逐受理序号](round6_steps.csv)|
|同一步是否保住体积分数与真实 TP|[联合判据](joint_scores.csv)、[全部占据率](fraction_scores.csv)、[原始材料三维数组正序](forward/maps.npz)、[逆序](reverse/maps.npz)|
|幅度估计与实际接纳有何不同|[原始提议](prior_candidates.csv)、[校正前后](amplitude.csv)、[第一条提议对照](initial_pair.csv)|
|额外读出的物理进度与成本|[每个非空气状态](state_scores.csv)、[同序号](fixed_steps.csv)、[跨实例前缀](prefix_checks.csv)、[分批费用](batch.csv)|
|取同样秒数能得到什么|[四个时刻](fixed_time.csv)、[常值区间](intervals.csv)、[时长](duration.csv)、[端点变化](endpoint_changes.csv)|
|先前直接拟合 χ 的 B|[已曝光主时钟](historical_B.csv)、[公共序号](historical_B_steps.csv)|
|物理工作和未完成成本|[正序成本](forward/costs.csv)、[逆序成本](reverse/costs.csv)、[正序逐次尝试](forward/attempts.csv)、[逆序逐次尝试](reverse/attempts.csv)|
|额外极化、逐频和方向反例|[正序波表](forward/waves.csv)、[逆序波表](reverse/waves.csv)、[正序留组删除](forward/blocks.csv)、[逆序留组删除](reverse/blocks.csv)|

## 数据和历史边界

Institut Fresnel 3D 的 `fresnel3d_TwoCubes_iop_processed` 和 `fresnel3d_CubeSpheres_iop_processed` 只有两件实物。这是对已曝光测量的冻结复演。原作者、出版来源、官方处理与文件恢复见[首次严格实验交接](../fresnel_strict/HANDOFF_ZH.md)和[测量恢复](../fresnel/HANDOFF_ZH.md)。处理列为 IOP 官方列，不能用 total 减 incident 替代。拟合 PP 保留原始饱和及缺测掩码。正序先 target-01 的 C、B、N、D，再 target-03 的 D、N、B、C。逆序把这八条完全倒置。

[私有分包程序](pack.py)复用[原始输入白名单](../fresnel/packet.py)。每台只收到下面 16 个文件。

1. 4.00 至 7.25 GHz 每隔 0.25 GHz 且剔除 5.25 GHz 的两个匿名 PP 拟合包，分别 28,107 和 28,081 条复数。另有两个预测键包，每包 45,927 个纯几何键。另有独立 TwoSpheres 仪器读数校准常量及测量视图名，共六件。
2. [本轮先验与物理连接](transfer.py)、[真实 PP 导数](coherent.py)、[四臂逐状态读出](post.py)、[第六轮原生成器](../fresnel_trajectory/trajectory.py)、[原加载入口](../fresnel_clock/replay.py)、[严格时钟](../fresnel_strict/solver.py)、[物理求解器](../fresnel/pair.py)、[原连续坐标网络](../implicit.py)、[三维核](../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py)及[测量约定](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)，共十份源文件。

严禁向云端发送目标材料、任何旧结果、名义目标几何、目标实测 TP、5.25 GHz 及带外测量、评分脚本和原始测量文件。两台机器独立串行运行，彼此不共享状态。每条臂均从空气重新装配。B、N 的每次网络拟合都重新初始化，从未使用跨目标权重。B 在 N 的原体积分数生成器中增加等迹 PP 波损失。D 用同一积分核拟合局部常数并共用幅度和质量投影。C 用原程序的纯物理路径。正式预算从读取校准和输入前至写出同步后的末个计时点。共同序号等额外读出另计。

历史最优只比较[原 χ 正序](../fresnel_strict/REPORT_ZH.md)、[原 χ 逆序](../fresnel_clock/REPORT_ZH.md)、[有效极化率正逆序](../fresnel_localfield/REPORT_ZH.md)、[体积分数正逆序](../fresnel_trajectory/REPORT_ZH.md)及[十矩正逆序](../fresnel_moments/REPORT_ZH.md)已封存的严格 210 秒三臂主预测。每件共 24 个历史值，不能把较早的受理状态加入历史候选。另列[异机 T4 续推](../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。后者的 210 秒是名义拟合预算，不用于同机速度比较。

## 三级封存

每个实例单独完成三级封存，正逆实例都到第三级之后才能开始本地评分。

1. `primary_sealed.json` 记录同机八臂的主端点和时钟。合格必须在 198 秒内完成受理，在 210 秒内把 7.50、7.75、8.00 GHz 的全部 6,561 个 TP 预测写出并同步。`primary.npz` 是主评分的唯一波来源。
2. `all_sealed.json` 包括原 17 频扩展重放和本机四臂共同序号的额外读出。`heldNN.npz` 的三频 TP 子集仅核对重放。正式主结果不用这份数据替换。若共同序号早于末端，另有 `common.npz`。
3. `clock_sealed.json` 记录每臂每个已审核非空气 24³ 状态的三频复波，能引用前两层本机结果时直接引用，否则按原读出函数补算 `tpNN.npz`。不从测量或其他实例填补。`transfer.json` 记录整机运行次序、结点核、幅度系数、PP 度量、支撑、导数精度门槛和分行设置。

[安全接收](receive.py)和[资格核验](qualify.py)检查封存、预测键、时间、原方程、提议和质量守恒。[离线主程序](score_transfer.py)在全部封存检查通过后才导入[四臂评分器](score.py)，由[体积分数评分](fraction_scoring.py)补充几何分解与历史门槛。[逐提议与同网络复算](metric_tables.py)及[第六轮对照](round6.py)均在两机资格审计通过后执行。正序和逆序各有一份 `manifest.txt`，路径相对本批次的根目录。打包以本页[总表](manifest.txt)为准，逐行相对下面 W 指向的数值目录。实例评分器的 `result.json` 只计前两层名册。总表还包含第三层和本轮元数据。认证、实测值和传输缓存不入包。

## 从已有预测复算

需要项目源码、对应已授权 IOP 实测数据及上述八批曝光的公开表。Python 3.10 以上、NumPy、SciPy、CPU PyTorch、Matplotlib 和中文字体。正式实例版本见[设备记录](clock_result.json)。从项目根目录执行。W 为已有数值包根目录，应包含 `forward/` 和 `reverse/`。V 为实测数据根。R 为新的空目录，以免覆盖正式结果。

```sh
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
S="$U/fresnel_transfer"
W="$J/fresnel_transfer"
V=.artifacts/port_maxwell_gpu_fresnel_20261207
R="$J/fresnel_transfer_recheck"
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R"
"$PY" -B "$S/check_transfer.py" --out "$R/transfer_check.json"
"$PY" -B "$S/qualify.py" --work "$W" --manifest "$R/manifest.txt"
"$PY" -B "$S/score_transfer.py" --work "$W" --vault "$V" --out "$R"
"$PY" -B "$S/recheck.py" --tables "$R"
"$PY" -B "$S/figures_transfer.py" --out "$R"
```

[合成核验](check_transfer.py)不读实物，检查小型互易三分量系统的复数导数、仪器共轭、显式 Gram、结点梯度和复数直接损失。[绘图](figures_transfer.py)调用[四臂图形模板](panels.py)，对两件实物、两个顺序、所有方法的三切面使用相同线性色标和等值面阈值。只重画已有图件时，把最后一行的输出目录改为已经含评分表和重建数组的目录。

## 在两个独立实例重新运行

重跑会产生新的时钟和受理序号，因此检验本次结论应先用已封存预测复算。若确需另作两次实验，在授权环境准备专用在线包。P 仅供传输，严禁入公开归档。

```sh
P="$R/private"
mkdir -p "$P"
"$PY" -B "$S/pack.py" "$P/input.zip"
```

在两台空白专属 CPU 上各自将该包解压到 `/content/ft`。第一个实例的 ORDER 取 forward，另一个取 reverse。在各自目录执行一次。出现 `CLOCK SEALED` 后才把纯结果枚举程序 [collect.py](collect.py) 放到 `/content/collect.py` 执行。

```sh
cd /content/ft
python -u -B research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_transfer/transfer.py \
  --order "$ORDER" --work sealed --online online > run.log 2>&1
python -B /content/collect.py
```

两份 `/content/ft_output.zip` 分别保存为 P 下的 `forward.zip` 和 `reverse.zip`。使用空的 W2 接收后核验。逐台验证成功后释放本人新建的专用会话，不触碰其他会话。两轮归齐后将上节 W 改为 W2，另取一个新的汇总目录。

```sh
W2="$J/fresnel_transfer_replayed"
for order in forward reverse; do
  "$PY" -B "$S/receive.py" "$P/$order.zip" --work "$W2" --order "$order"
done
"$PY" -B "$S/qualify.py" --work "$W2" --manifest "$R/replay_manifest.txt"
```

## 读表时易混淆的字段

- `primary` 为冻结的 210 秒主端点。`within` 取同机四臂最大公共受理序号。`across` 取同一实物两台机器八臂最大公共序号。0 是空气，1 是低频续推种子，`fine_updates` 排除这两项。
- `accepted_s` 是材料受理时刻，`primary_s` 是主波写完时刻，`primary_on_disk` 才表示指定时钟已写出主预测。完整三频读出必须通过资格审计。`duration.csv` 中两个兼容口径沿用旧程序，本轮都只用各自实例真实预测。切勿相加。`first` 和 `repeat` 在当前前缀检查里分别代表正序和逆序。
- `fraction_scores.csv` 以相同的名义占据率平方和为分母。`fraction2`、`over2`、`cross2` 加起来等于 `chi_rel` 的平方。`air_fraction2`、`interface_fraction2`、`interior_fraction2` 加起来等于 `fraction2`。`scale_loss2` 和 `orthogonal2` 分别是全局比例偏差与非比例误差的另一种正交分解。定义与导数见[体积分数说明](../fresnel_trajectory/THEORY_ZH.md)。
- `prior_candidates.csv` 记录所有实际调用，含被拒绝、部分审核和迟到者。`amplitude.csv` 中的校正前后幅度与生成器峰值都早于再过滤。正式受理的峰值和总量来自单独保存的物理状态。`initial_pair.csv` 只验证两臂首个提议的多项统计量，不能当作逐体素相同的证明。

- `metric.csv` 每行是一条 B 内层提议。`first`、`adam`、`mass` 依次对应初始化、完成 64 步、质量投影后。`image` 与 `pp` 均使用与截断占据率 u 的差，`proposal_pp_squared` 则为当前真实 J 作用在材料提议 v−z 上的归一波偏移平方。后者没有除迹。平滑项、盒约束和全波审核另算。`metric_tones.csv` 中各频校验只用合法 PP 行。
- `total_s` 在 `metric.csv` 内指 Gram 构造与校验，包含 `assemble_s`、`syrk_s` 和 `audit_s`。`fraction_s` 含第六轮体积分数流程和内层拟合 `inner_s`。这两大部分均在 `total_prior_s` 内。`costs.csv` 中 `probe_jv`、`probe_jh` 为相对于原物理流程增加的独立核验调用数，`gram_s` 已计入 `neural_s` 和 210 秒时钟。不可重复相加。
- `same_network.csv` 按同机 B、N 共同达到的每一受理序号逐条对齐，`common_pair` 标明较短者的最后状态。`network_waves.csv` 的 `squared_gain` 为 N 减 B 的归一平方误差，正号支持 B。`round6_B.csv` 的 `within` 取同顺序的第六轮 B 和本轮 B 两条路径，`across` 取两代各两条 B 路径。与本轮共同八臂的冻结机制判据分别列出。
- `clock_result.json` 的 `strict_all` 为所有主端点门槛。`mechanism_waves_all` 为本轮八臂最大共同序号上的 TP 机制检验。上一轮保留字段 `mechanism_joint_all` 仅附加占据率，`mechanism_round6_all` 记录对历史 B 的额外比较，均不代替本轮两条主判据。
- `clock_result.json` 的 `maximum_replay_delta_N_tp_pp` 只对 `same_network.csv` 中 `common_with_history=True` 的各组最后可比序号取最大值，约 \(5.71\times10^{-8}\) 个百分点。若把全部历史共有序号都计入，最大绝对差约 \(7.64\times10^{-8}\) 个百分点。`common_network_wins` 只统计 B 与 N 在各组最大共同序号的胜次。
