# P7-v2 数据、复现与交接

[研究结论](REPORT_ZH.md) · [数据表索引](TABLES_ZH.md) · [实验冻结](FREEZE_ZH.md) · [理论](THEORY_ZH.md) · [发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p7-v2-realtime-20261212)

## 从保存的波开始

[开域与合并图表](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p7-v2-realtime-20261212/pm-p7-v2-realtime-replay.zip)和[高 Q 独立实验](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p7-v2-realtime-20261212/p7v2_pec_evidence.zip)可以分别解压使用。开域包包含主报告、展示页、代码、开放空间测量与全部终局。闭腔包包含高 Q 的全部测量、终局、器件、生成器和校验程序。二者相对路径不同。不要把两个解压目录合并。网页 [三维比较](viewer.html) 和 [净信息计算](phase.html) 已内嵌显示用数据，不需要启动重建。

以下使用 POSIX shell，Python 3.13、NumPy、SciPy 和 Matplotlib。数值代码对单线程 BLAS 设置了环境变量。先把两个 ZIP 放在同一目录。

```sh
unzip -q pm-p7-v2-realtime-replay.zip -d open
unzip -q p7v2_pec_evidence.zip -d pec
python3 -m venv .venv
. .venv/bin/activate
V=research/pm_ext_p7_v2_realtime_adaptive_oed_20261212
python3 -m pip install -r "open/$V/requirements.txt"
export P7V2_PEC="$PWD/pec/evidence"
sh "open/$V/reproduce.sh" replay check_open
sh "pec/$V/cavity/reproduce.sh" replay pec/evidence check_pec
```

只复算开域时，略过第二个解压、环境变量 `P7V2_PEC` 和最后一行。也可以在已有完整数据的项目根把 `open/` 去掉，并设置 `P7V2_PEC="$PWD/.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity"`。每次开域重算使用新的空输出目录。所有重写都在副本内。源代码在 `check_open/$V`，测量和预测在 `check_open/.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212`，新评分在 `check_open/$V/evidence`。如需指定解释器，设置 `P7_PYTHON` 为其绝对路径。

### 各入口重新计算哪些量

|模式|工作与边界|
|---|---|
|[replay](reproduce.sh)|按已测墙钟重放每一次开域采购，检查可见前缀、贪心命令、热噪和时钟。核验终局封存，再由材料与端口数组重算双留出、早期与最终材料、配对、删一件和压缩判据。重算真值 64 维信息与延迟曲线，绘制切面。设置 `P7V2_PEC` 时另从 740 组闭腔原始数组重算指标并合成三维查看器。|
|fields|使用封存的观测与预测，从四频重新求 12³ 与 24³ 原场，建立局部导数，枚举全部三态，复算不同接线和场演化。需 C++17。仅重绘时，在解压的副本中执行 `python3 "$V/fields_v2.py" --render-only`。|
|fit|保留原始计费测量，隔离所有旧求解端点，从同一初值独立跑完整开域非线性反演、停滞续算、复核、重新封存和评分。|
|fresh|重建开域新材料源和空场缓存，重采全部开域条件，再执行同一反演流程。时钟随主机负载变化，串行波会变化。原生核编译需 C++17。旧母本原波和 84 条相同的静态测量仍按合同复用。|
|timing|编译原生核，用保存的前缀重复三遍实测，并开启四次 48 秒主机定时回放。输入不变，单列新的时钟。|
|router|独立运行 Walsh 解析网络、配对噪声和多口直解校核，重画可控性的条件正反例。重测其决策时钟。|

副本含原发表图表以便对照，每个模式只更新上表指定的产物。`fit`、`fresh` 的主要输出是逐条测量、证书和评分表。需要引用新值时请使用重算的 CSV，正文固定为本次发表的数值。若使用别的硬件、不同的 FFT 后端或定时，局部极小点与实际时延都可能改变。

```sh
sh "open/$V/reproduce.sh" fields check_fields
sh "open/$V/reproduce.sh" router check_router
sh "open/$V/reproduce.sh" timing check_clock
JOBS=2 P7_SIMD=1 sh "open/$V/reproduce.sh" fit check_fit
JOBS=2 P7_SIMD=1 sh "open/$V/reproduce.sh" fresh check_fresh
```

`P7_SIMD=1` 编译前一轮的四右端 12³ 卷积，先由随机场验证再用于求解。默认 `P7_SIMD=0` 为 SciPy，耗时更长。Windows 交叉编译见[说明](SOLVER_ZH.md)。闭腔的 `fresh`、`time` 和分段重算用[独立入口](cavity/HANDOFF_ZH.md)。所有包都是研究数据，评分方可以看见真值，不能把整个目录作为真实在线控制器的输入。

## 数据血缘与盲测边界

- 原研究为 V8 母稿（项目内文稿《Port–Maxwell》，port_maxwell_report_v8.pdf，定理 4.2）、[第一轮 P7](../pm_ext_p7_adaptive_codebook_20261212/) 和 [12³/24³ 基准](../port_maxwell_highres_3d_benchmark_20261211/)。合成仪器和物理代码由 Inv_SLAM 项目生成。六件经典体模已在过往研究中曝光，目的为配对复查。36 份历史终点沿用原合同。不得把本轮更多的 GN 试步归因给控制器。
- 本轮另生成 [6 件偏心材料](OPEN_SPARSE_ZH.md)和 [10 件闭腔材料](cavity/FREEZE_ZH.md)。这是项目内生成、分步封存的合成检验。几何生成者见过真值，策略不读取位置、形状、个数、实际器件容差或原始留出。开域 `sparse_01` 两条训练端点参与高精度求解器开发。高 Q 的扩池和粒子审计用了已曝光的十件。不能把这些结果称为新一批独立外部盲验。
- 开域首次协议后，在封存前增加[原生重采](HOST_ZH.md)、[接线 A](wiring/FREEZE_ZH.md)和[删除位置反馈](FEEDBACK_ZH.md)。H1/H2 的几何可知，实际测量隔离。训练终点和独立审计已固定才允许读标签。模拟仪器 [collect.py](collect.py) 内部需要保存的真网络形成新码读数，[控制器](controller.py)、[原生核](hot.cpp)和 [GN 核](converge.py) 仅接收各自接口上的合法数组。不是密码学隔离。
- 查观测请用手册四族 `pm_p7v2_open_20261212`、`pm_p7v2_sparse_open_20261212`、`pm_p7v2_sparse_pec_20261212`、`pm_p7v2_walsh_20261212`。完整 ID、指标口径和附件寻址见[索引](TABLES_ZH.md)。所有独立性按材料计，频率、噪声、实现及控制器为配对条件。没有跨对象训练或调参，删一件是稳定性诊断。
- 预计算、控制、全波重建、数值续算和独立复核各有独立计费。M4 测量了每一次控制决策和四场主机节拍。物理时隙为模拟合同，未接开关板或射频仪表，不能推断总线、器件稳定时间或硬实时最坏界。

## 计算路径和勘误

M4 的开域运行使用 Python 3.13 和 NumPy 2.5.3，i9 配对复算为 Windows x64 和 NumPy 2.2.6。四立方、偏心核壳、空心立方以及新材料 01–03 在 M4，双立方、交叉条、渐变壳和新材料 04–06 在 i9。同一物件的固定接线原始求解全在同一机器。接线改变的额外 24 组、统一高精度修正均在 M4。i9 只收合法成像波和名义留出几何。各臂的硬件与校正时间见[求解表](evidence/solver_receipts.csv)。

初版 Windows FFT 旋转因子符号错误，单次卷积对 SciPy 相差 0.690，未放行到正式反演。修正后两频差均低于 $1.5\times10^{-7}$。在同一份 70 dB 四立方体 24 码空场 D 波上，两机均用 31 次评估，终点材料相对差 $5.48\times10^{-7}$，H1/H2 预测差分别为 $1.09\times10^{-7}$ 和 $1.37\times10^{-7}$。连同另六份调度重叠的双立方 70 dB 扫描，[七次跨机比较](evidence/cpu_overlap.csv)的评估数全部相同。最大材料相对差为 $1.90\times10^{-6}$ 以内。这不能保证所有初态和噪声下不换盆地。预计算与温启动不计作隐藏的额外在线时间。一次开域空场与局域模板准备分别用 0.223、0.176 秒，含各档静态设计共 8.004 秒，缓存 42,710,550 字节。

M4 首次无分区作业达到分配给本机的 108 个 24 码端点后切换排程，进程池中止。按同一原始输入与已存端点续算。跨区重复结果不重复计入统计和正式求解费用。所有旧物理输入保持原状。初算失败、高精度段及独立复核均留档。参阅[原证书](SOLVER_ZH.md)、[首轮续算](REFINE_ZH.md)和[触限后补算](CONTINUATION_ZH.md)。

## 文件与恢复

- 主目录的 `legal`、`pred`、`audit` 和 `seal.json` 保存开域会话。`native`、`wiring` 分开保存。删反馈在主目录以 `_uniform` 区分，单独封存于 `uniform_seal.json`。主表 `original_name` 表示解的归属，`shared_input` 表示同输入重用。`pre_refine` 与 `wiring/before` 是校正前端点。
- 附件保留可重算的 Python、C++、三维数组、封存和图件。临时跨机传输件、机器相关二进制、临时核缓存和应用账号不进入公开附件。正式统计不使用跨机试运行的重复件。
- 从头做独立复算时可按脚本顺序分段，`batch.py --indices` 按 0–11 物体编号分派。每个工作目录只运行一个写入同一观测的进程。未封存时已通过对应核对的端点会跳过。不可用新采波搭配旧封存。

## 独立重放和追加诊断

本轮在隔离目录实际执行了开域 `replay` 并接入闭腔原始数组。119 项相同输入核查通过。开域固定接线从 792 个会话恢复 12,960 个码字与 1,224 次决策，码序全匹配，重放复波最大绝对差 $1.39\times10^{-17}$ 以内，时钟总和偏差不超过 $3.56\times10^{-14}$ 秒。改线的 24 个会话由 [wire.py](wiring/wire.py) 独立核验。重算的开域 816 行评分、238 组配对、压缩门限、逐件定位、反馈调换、信息汇总及四个诊断终点均与原表一致。

闭腔由另一份[原始数组计算](pec_check.py)对表，740 行材料、IoU、背景误报率与预算重合，H1 与 H2 的最大差分别为 $4.17\times10^{-17}$ 和 $5.56\times10^{-17}$ 以内。原始闭腔全波和粒子重放见[独立记录](cavity/HANDOFF_ZH.md)。完整正式求解已实际运行，未从空目录再做第二遍全部硬件计时和全套非线性求解。网页的两组选择器在本地按参数组合重放。

开域另有[事后初值试验](BASINS_ZH.md)，其输入、每个分段解和复核保存在 `postfit/<原会话名>/`。`replay` 重新计算原训练目标和两个可行点，读取已存的四条补充轨迹，检查分段对应关系并重算终点评分。若需从初值重新求解，在全新 `fit` 的工作副本完成后，从含 `research`、`.artifacts` 的该副本根目录执行以下两行。它们不会改写主表。单独重跑同一脚本会沿用已有分段。

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$V/postfit.py"
python3 "$V/basin_plot.py"
```

归档结果采用 M4 的四右端核。以上命令默认 SciPy。若已用 `P7_SIMD=1` 构建并复算 `fit`，可对第一行同样设置该变量。补充初始材料来自额外 24 码的测量，原接线正式反演不接收这一初值。母稿源文件在原项目 research/port_maxwell_v6_blueprint_20261209/ 下，未在本次包内分发。第一轮与其他公开历史研究见项目网页。附件仅带本次重算所需的父源文件。

