# 四频三维复现实验

[多频三维报告](REPORT_ZH.md) · [完整计分表](TABLES_ZH.md) · [物理主张与冻结口径](FREEZE_ZH.md) · [母基准](../../port_maxwell_highres_3d_benchmark_20261211/REPORT_ZH.md) · [P2 网格敏感性实数表](../../pm_ext_p2_fixedpoint_spectral_20261212/acquisition/grid_effect.csv) · [转移罚项](../transfer.py)

## 1　数据边界

在线复算优先直接使用本研究发布包的 `highres/legal.zip`。其 18 份带噪条件已经包含训练所需的四频编码波、标称负载与各实轴噪声标准差。解压到空工作目录后，按下节的在线命令运行。原始采集目录只在重建此包或从头装配离线评分材料时需要。原始评分材料来自[母高分辨率发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211)及[P2-v2 发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-highcontrast-20261212)。已有发布版预测和两套签封时，不要重新签封或覆盖预测。装入相应评分库后直接用 pack_offline.py --include-predictions 制作离线包。

母轮 Inv_SLAM 三维高分辨率基准位于 `.artifacts/port_maxwell_highres_3d_benchmark_20261211/`。高对比输入由 Inv_SLAM P2 与 P2-v2 的独立细网程序生成，冻结说明原路径为 `research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/acquisition/FREEZE_ZH.md`，数据路径为 `.artifacts/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/acquisition/`。每个几何沿用对应采集条件的器件容差及热噪。母六体模与两种峰值 9 的测量已有结果公开史，其余同族扫描不增加独立几何数。

- 偏心椭球核壳的核峰值 εᵣ 为 6 或 9，壳的对比度取核的 5/8，对应壳 εᵣ 为 4.125 或 6。带通孔的空心立方体采用同两档实壁介电常数，空腔保持空气。峰值 9 的两组条件原样来自 [P2 第一轮采集](../../pm_ext_p2_fixedpoint_spectral_20261212/acquisition/README.md)。
- 另有两枚半径不同的球。以 3 GHz 真空波长为单位，半径为 0.246 和 0.188，间隙为 0.036，仅相当于 24³ 参考格的 0.69 格。不能据此判定重建在连续几何上真正分开了两球。
- P2 的[独立 24³ 与 32³ 网格比较](../../pm_ext_p2_fixedpoint_spectral_20261212/acquisition/grid_effect.csv)已提供定量反例。峰值 9 的核壳与空心体分别投到 12³ 后，实材料相对差为 2.37% 与 6.60%。扣空场后，清洁训练波网格差为 51.03% 与 54.28%，H1 为 70.60% 与 52.76%，H2 为 97.17% 与 56.28%。分母均采用 32³ 结果。上述数字是两份原采集的网格敏感性，不能作为本轮算法误差、误差下界或其余条件的估计。本轮在同一 24³ 参考下进行配对，未检验连续介质极限。

`pack.py` 仅复制同期程序、标称加载以及各条件的带噪 coded 波与每实分量标准差到 `legal.zip`。包中没有材料、留出、真实容差、其他视图、虚拟网络重建或旧反演答案。在线求解只接收前四频标称加载和训练波。标称第五频加载只供带外预测。程序不按物体或信噪比选方法和超参数。

## 2　运行顺序

重新打包时从仓库根目录执行。已有发布版 `legal.zip` 时跳过 `pack.py`。需要 Python、NumPy、SciPy 1.16 及以上，CUDA 在线端安装 PyTorch，制图端安装 Matplotlib。在线与离线使用不同工作目录。压缩包中所有文件保留相对仓库根目录的路径。

```sh
D=research/pm_ext_p1_v2_pfsom_breakthrough_20261212/highres
W=.artifacts/pm_ext_p1_v2_pfsom_breakthrough_20261212/highres
python -B "$D/pack.py"
```

把生成的 `$W/legal.zip` 放到独立在线机器的空目录中，解压后重新设置同样的 D 与 W。每件轮换方法次序，合用同一前缀并全额计入各自预算。下述一次运行包括 18 个主条件各三臂与 4 个额外初值条件各两臂。

```sh
python -u "$D/run.py" --device cuda --methods dbim root actroot --with-basin --save-prefix --tag final
```

若在同一设备分时启动，先运行 `--methods dbim --with-basin --tag base`，随后运行 `--methods dbim root actroot --with-basin --from-prefix --tag final`。前缀恢复使用同机已有的四频原状态缓存，保留原实付时钟。可用 `--cases` 列出单个或多个训练条件进行分批，跨设备不得拆散一对方法。中断后重新执行同一命令会跳过已完成的完整配对。只运行 `--check-only` 可检查解析切线和原状态精度。CUDA Graph 不可用时，各比较臂统一用 `--eager`。CPU 的 `--device cpu` 可用于接口测试，墙钟和端点会随设备改变。

将回传的 `$W/final.zip` 按相对路径解压到本地仓库。先签封，再允许读取参考。离线评分既可本机单线程调用 `analyse.py`，也可单独打包给 CPU 工作目录。

```sh
python -B "$D/seal.py" --methods dbim root actroot
# 在同一在线设备执行
python -u "$D/extend.py" run
# 在本地取回 $W/extend.zip 并解压，完成补充预测签封
python -B "$D/extend.py" seal
python -B "$D/pack_offline.py"
```

解压 `$W/offline.zip`、`$W/final.zip`、`$W/extend.zip` 到独立离线评分目录，保留相同 D 与 W，运行下述脚本。若以 `pack_offline.py --include-predictions` 装包，只需解压 `offline.zip`。母数据与评分端均不用再次执行材料优化。

```sh
python -u "$D/analyse.py"
python -u "$D/chords.py"
```

在有独立参考和封存材料的离线目录中继续运行下两行。若在远端评分，收回 `$W/scores.zip`，另取 `$D/evidence/chords.csv`、`$D/figs/` 和 `$D/TABLES_ZH.md`。矢量 PDF 由体素网格、可见多边形和数字曲线直接绘制，PNG 供网页预览。

```sh
python -B "$D/plot.py"
python -B "$D/tables.py"
```

## 3　比较方法

[device.py](device.py) 复用母 Fixture 的三分量核、场采样、背景阻抗、加载端口和开路探头。CUDA 只改变原场的数值线性求解，以对角预条件的独立批量 BiCGStab 加速，必要时用同一离散矩阵的主元 LU 和残差改进。所有右端均以复双精度重新代入同一场方程。原核和入射的离散精度保持母约定。运行开始还用无秘密的弱散射材料与原 MaterialObjective 核对双边切线与伴随，并由 CPU 重新评估原残差。共用设备准备时间另计。

[online.py](online.py) 采用原母测量上三角、实虚拼接和固定 1920 个实自由度的归一化。若 R = (I + Z)⁻¹，开路场逐端口排列为 E，原端口 Z 对实材料的导数为逐体素的双线性积。将端口变换先乘入两侧得到 (R E) 与 (Rᵀ E) 的逐体素双线性积，再乘 2 倍原端口常数和色散因子即可形成 ∂S/∂x。此式不把数值上的 Z 强行对称化。之后严格使用原加载转移切线。第一次四频通过后，root 对母罚项每一行使用精确平方根轮廓及其精确导数；算法选取只参考先前的小腔开发轮。

dbim 与 root 使用同一材料空间、投影盒、延拓、TRF-LSMR 及有界 Gauss–Newton 的 Armijo 检验。时间前缀只允许选取已完成原场审计的四频接受点。每个不同输出材料重新解算全部训练端口和留出预测，相同材料跨预算合并重解，预测费用逐端点列示。完整预算同时给出每轮实际停止码，目标值、步长或投影梯度触发停止均不意味着得到全局极小点。

附加 actroot 与 root 用完全相同的根号罚、相同频率延拓和相同初值。actroot 在每个已接受的 x 上令 wᵢ = 1/√(1+gᵢ(aᵢx)²)，构造 H = KᵀK + Dᵀdiag(w)D，并以 H 加对角阻尼构造盒内二次步。活动集内迭代到上限时，保留二次下降的可行点，在原方程审计后只接受真实目标下降的更新。求解器调用的 QP 和阻尼试探计入全部在线开销。完整停机遵循 235 次四频候选上限，正停止码与用尽预算分别计数。额外初值不重复该附加臂。

## 4　表中口径

- `metrics.csv` 含每件每预算端点。Rel-L2 以 12³ 投影为分母，fine 版与原 24³ 参考比较。内部为所含细格全部非零的粗格，背景为所含细格全空的粗格。IoU 在 24³ 上以相同阈值 0.30 二值化，完整附表另有 0.20 至 0.50 的扫描。
- H1 统计 768 个新探头复波，H2 统计 240 个新频上三角复波。`contrast_relative` 扣同一空场、以带噪目标散射为分母。`clean_contrast_relative` 改以无噪散射为分母并使用无噪参考。另列原始总波 `raw_relative` 和绝对误差折成的噪声倍数 `sigma`。器件容差只在离线参考中使用。
- `trajectory.csv` 保留四频入池及所有接受点。`x_weak_square` 是欧氏正交弱方向绝对平方和，`x_weak_over_truth` 除以投影真材能量，`x_weak_share` 除以本次总误差能量。数字与单位一并解读。参考导数在真材非零支撑上精确消元，再回填全域场。弱区按原 P1 的噪声判据和相对秩阈值固定。原 6 件的 2 档信噪比复用同一材料奇异向量，各档依据自己的已知测量噪声划分阈值。
- `seconds` 表示被选材料首次完成该次审计的时刻，`realized_wall` 表示本预算内已用的在线时间，`wall_total` 表示整条路径实际结束时间。`prediction_seconds` 是独立重解耗时，`charged_seconds` 等于预算内在线时间加独立预测耗时。重放的短预算时间来自完整运行的已付前缀。真实采集时间另计。
- `summary.csv` 按同信噪比或相同峰值取方法中位数及均值。`paired.csv` 的差值方向为 root 或 actroot 减 dbim。`paired_summary.csv` 先做同件差再取中位数，并给各指标改善件数。`joint_win` 同时要求整图、弱平方量、扣空场带噪 H1、H2 改善，`joint_clean_win` 使用无噪留出。额外两档初值独立呈现，均不并入主队列。

- `solver_pairs.csv` 与 `solver_summary.csv` 单独以 root 为参照，比较相同轮廓下的优化器差异。`active_steps.csv` 保留每次阻尼试探、盒内求解的迭代数与 KKT 标志及真实接受情况。

`trajectory.csv` 的 `prior_reduction` 在每个已接受的材料上用同一材料的母罚平方作分母。由原本记录的总目标与白化数据项之差还原实际罚平方，计算 1 减实际罚平方与母罚平方之比。共享的首个四频材料使用根号度量构造完成后的诊断值，时间仍按原首次接受记录。该量只描述同一 x 上惩罚放宽了多少，不能替代误差和新波改善。

[单线程 CPU 先导计时](evidence/pilot_timing.csv)只覆盖 70 dB 四立方体。三臂共用同机 10.135 s 四频前缀，DBIM、Root-TRF、Root-活动集完整停止分别用 142.843、163.574、82.700 s。先导仅用于估计机器需求，不加入正式三臂结果。

`wall_metrics.csv` 保存单独的 300 s 延续试验 54 个主端点。`wall_summary.csv`、`wall_paired_summary.csv` 和 `wall_solver_summary.csv` 依次给出方法分层统计、相对母法和相对相同根号轮廓的配对变化。该试验从原末点重启，按剩余实付墙钟限制新候选；`wall_trajectory.csv` 单独列出从旧端点开始的增量轨迹。

## 5　中断后的实际调度

设备回收使部分已完成的主轨迹无法在原实例进行延续。实际路径详见[交接清单](HANDOFF_ZH.md)及[按组调度脚本](grouped.py)。在保留原协议全部计算参数的前提下，一个完整条件是同机分配单位。前一设备中无需续算的完整组继续计入；没有完成全部比较或无法同机续算的组按原初值整组三臂重放，绝不把不同设备上的臂拼为同一对。重复运行的计时另列。独立工作目录中保留 `legal.zip` 的原路径，并复制 `extend.py`、`grouped.py` 至同一源目录。复现按组调度的 12 组时可直接执行下行。

```sh
python -u "$D/grouped.py"
```

`--groups` 可列出需重放的完整组名，附加初值以例如 `shell_e06_70_init050` 标识。归档路径仍为 `predictions/` 和 `extend/`。汇总后分别用 `seal.py` 及 `extend.py seal` 签封。如跨机器合并，使用 `pack_offline.py --include-predictions` 生成独立评分包。

## 6　截止索引勘误

原在线读出函数遍历预算字典本身，取得了 short、long、full 三个字符串。NumPy 对升序数值时钟和这些字符串的隐式比较会误选末点。这影响预算读出，不影响逐频延拓、材料轨迹、物理审计和已付时钟。归档中的原材料与逐点时序可据实际墙钟重新选择。签封前先对每个预算 B 取所有满足 t ≤ B 的接受点数量减一。`run.py` 已改用数值数组并对照该计数，不再依赖字符串比较。

[读出修复程序](replay_clocks.py) 在完全隔离的训练环境中，仅对缺的预算材料用同一离散原方程重新求训练、H1 和 H2 复波。仪器与训练测量保持不变，反演器未读取任何回放结果。所有从原轨迹产生的新增预测都按实际外推时钟列示。同机在线成本由原始按件轨迹承担。`metrics.csv` 中 `prediction_origin` 区分原端点、补齐的预算读出及补时端点。受影响的旧选点索引、原选点时间和更正后的对应项见[时钟勘误表](evidence/clock_repair.csv)。新增读出设备、初始化、对应物理试算及总费用见[独立计费](evidence/clock_receipt.json)。不把未经修复的末点误当短预算成果。

修复前的原输入包保存在 `legal_original.zip`，被替换的旧读出保存在 `budget_v0/`。如果从旧结果复现这一勘误，只在未签封的训练副本中执行 `replay_clocks.py plan`，独立训练机器上执行 `replay_clocks.py run`，然后在收集端执行 `replay_clocks.py merge`。修正版输入包直接按数值时钟生成预算端点，不需要这一步。
