# 路线 B 复现

从项目根启动，环境为项目 `Gaussian/.venv_nn` 的 Python、NumPy、SciPy、PyTorch、Matplotlib。下列变量展开时保留用户目录的空格和撇号。所有已登记观测、原九点因子及原 Maxwell 审计来自只读继承资产。公开仓库只读检出后，需按数据清单取现有 Part 1、Part 2、Route A 的冻结输入。 [卷数据和留出合同](DATA_SOURCES_ZH.md) · [单频冻结合同](FROZEN_MAC.json) · [诊断冻结合同](FROZEN_DIAGNOSTIC.json)

~~~sh
PY=Gaussian/.venv_nn/bin/python
TASK=.artifacts/pde_response_tsom_20261202
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
~~~

## 物理算子和表示

附件的独立小矩阵脚本与真实原无损盘元核分开运行。真值只在这组离线诊断和封存评分使用。固定低频种子、环带、投影状态残差和完整状态残差以相同有效秩读到自己的 Fourier 对照。对残差种子用训练端口与已付早期材料重放 12 步辅助电流。报告早期材料原档和这 12 步的开发成本。分组 hard 锁始终以当组实际接收行定义。矩阵回执用 n×源列，参考材料统一存 C 顺序。

~~~sh
"$PY" -B "$TASK/theory_source/verify_pde_tsom_algebra.py" --output "$TASK/verification/attached_algebra_replay.json"
"$PY" -B "$TASK/routeb_diagnostics.py" --layer 1
for seed in low annulus residual residual_full
do
  "$PY" -B "$TASK/routeb_diagnostics.py" --layer 2 --seed "$seed"
done
"$PY" -B "$TASK/routeb_diagnostics.py" --layer 2 --seed residual --protected-anchor
"$PY" -B "$TASK/routeb_diagnostics.py" --layer 2 --seed residual_full --protected-anchor
"$PY" -B "$TASK/routeb_space_angles.py"
"$PY" -B "$TASK/routeb_schur.py"
"$PY" -B "$TASK/routeb_resonance.py"
"$PY" -B "$TASK/routeb_reference_metrics.py"
"$PY" -B "$TASK/routeb_tq_ablation.py"
"$PY" -B "$TASK/routeb_tq_transfer.py"
"$PY" -B "$TASK/routeb_tq_transfer.py" --score
"$PY" -B "$TASK/routeb_verify.py"
"$PY" -B "$TASK/routeb_prior_audit.py"
"$PY" -B "$TASK/routeb_large_probe.py"
~~~

原目标测试中，原核以稠密盘元矩阵重算。稀疏伴随以独立稀疏转置求解重算。方向导数用双边差分。真实源掩码做独立 SVD，核对 `J_D`。同一点比较 FFT 与显式 Fourier、显式与隐式九点的物理方向及目标。Schur 全谱单独用同一真实状态、同一加权端口与完整实材料坐标重算。

## 付费轨迹和配对盲测

生产入口只打开四个拟合清单。原频无损全波训练误差加固定弱先验负责选点。更新门使用 E01 开方，Hard 与 Soft 各自比较同一个暗增量秩、同一坐标规范、相同先验和相同仿射保留规则。显式与隐式语义控制在开发版；传统基线的不同坐标、先验或全波校正列入账本。Mac 同一观测各方法串行轮换，观测之间运行最多六个工人。墙钟包含公开输入加载、接收分解、设备设置、各阶段和当时完成的原方程审计。保存数组与离线评分另外列出。

~~~sh
"$PY" -B "$TASK/routeb_online.py" --queue austria \
  --ids austria_eps4_400MHz austria_eps3p5_400MHz_limited180 \
  --arms fourier_hard explicit_fourier_hard pde_hard implicit_pde_hard a_metric_hard fourier_soft pde_soft \
  --steps 60 --stride 15 --out "$TASK/development/replay"
"$PY" -B "$TASK/routeb_campaign.py" --workers 6
~~~

队列返回齐全后按冻结合同比较。先封存预测索引与候选数组，才由离线程序访问标签与留出端口。参照 `SCORE_PLAN_ZH.md` 选择完整声明、共同已付时间前缀和共同更新前缀。共同更新门保留每法截止前确已支付的候选。95% Bootstrap 以独立物体为单位，Austria 六条件共享一个几何。Fresnel 逐源保留核验过的训练行，对适用布局分别评分去互易留源与留收。所选辅助电流若已保存，额外解一次同原频残差方程核对式 (13.5)。 [评分合同](SCORE_PLAN_ZH.md) · [源掩码与训练隔离](data/SOURCE_VERIFICATION.json)

~~~sh
"$PY" -B "$TASK/routeb_score.py" --help
"$PY" -B "$TASK/refresh_routeb_summary.py"
"$PY" -B "$TASK/make_routeb_figures.py"
~~~

## RTX 礼让队列

仅在受保护 Carve 后续评估、Part 2 既有队列、Route A 已排 CUDA 均完成，并取得共同租约和实际空闲复查后上传。三个独立网格队列覆盖两件材料。每条共同 1λ 暖启动计入原付费前缀，后续每个候选仍由原无损盘元方程完成训练审计。正式大网格数据适合机制诊断。样本规模不足以估计 12 件队列成功率。 [判别闸门](LAYER2_DECISION.json) · [礼让与回传](dispatch/RTX_DISPATCH_ZH.md) · [作业计划](dispatch/plan.freeze.json)

~~~sh
python3 -B "$TASK/dispatch/xinan_routeb.py" probe
python3 -B "$TASK/dispatch/xinan_routeb.py" validate
python3 -B "$TASK/dispatch/xinan_routeb.py" run
~~~

若本地守护已在运行，直接观察 `dispatch/xinan_wait.log` 和 `dispatch/returned/routeb_narrowed_v1/`。每组回传齐全后，在 `routeb_score.py seal` 中指定 `--plan` 和对应 `--job`，再用 `routeb_score.py score` 对原频最终材料状态及真实未见源独立复算。多频跨框架沿原 Part 2 计费合同，DBIM 对照以同实付时间为主。未到达的阶段和仅付得起空气参考的阶段保留为结果。

## 十二条实现约束核对

|约束|实际实现与回执|
|---|---|
|1 电流逆的次序|以同一数值稀疏因子求解后乘外侧旧对比度。独立核对与背景稀疏矩阵直接乘法的一致性。|
|2 正伴随|先乘实材料，再做因子的共轭转置回代。复数推广中外侧尺度要共轭。本轮盘元尺度为实数。|
|3 冻结材料|同一不可写参考同时生成外侧乘法和内侧因子，原目标的实时材料始终单独更新。|
|4 近似内解|4 步零初值阻尼 Jacobi 单独成臂。恒等式和背景矩阵乘法分别计数并保存实测差距。|
|5 接收相容|逐源保留实际缺失掩码，只有掩码一致的源才共享 SVD。Hard 保留原训练数据项。|
|6 有效秩|投影后按 SVD 判秩，以预定 Fourier 列补足。保存每组实际秩、正交误差及可见泄漏。|
|7 列缩放|各候选按计算所得响应建空间，未放置独立列的额外 θ。|
|8 搜索度量|九点逆用于生成基。路线 A 对照使用正定的受限原频 Hessian Gram，保持 Fourier 空间。|
|9 材料块|采用正确的 t 变换和 E+βJ。带光滑与 TV 时执行完整目标有界下降，全目标独立差分。|
|10 仿射更新|保留完整旧电流，并给 Fourier 相同宏阶段和锚规则。随机环带无须引入，确定性轮换控制核对累计方向数。|
|11 材料切向|本轮正式响应使用 Fourier 种子。状态残差筛选另行保留 −R 及其传播。材料方向乘总场的切向快照未进入正式队列。|
|12 原始无损复算|在线只以原频盘元 Maxwell 选择已付材料。独立评分另解原状态和保存的残差 RHS，逐端口核对式 (13.5)，并核对留出掩码。|

[独立数值](verification/independent_double.json) · [完成覆盖](verification/delivery_reconciliation.json) · [物理算子账本](COST_LEDGER.csv)
