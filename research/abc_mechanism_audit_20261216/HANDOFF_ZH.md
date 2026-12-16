# 三篇论文的补实验交接与复算

[结论与英文写法](RESULTS_FOR_GEMINI_ZH.md) · [A1](A_ZH.md) · [B1](B_ZH.md) · [C1](C1_ZH.md) · [C2](C2_ZH.md) · [冻结](FREEZE_ZH.md) · [复算包 abc-replay.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/abc-mechanism-audit-20261216/abc-replay.zip)

## 入口与存放

下载复算包，在空目录解压。保留 `research/` 和隐藏目录 `.artifacts/` 同级。项目中本轮目录为 `research/abc_mechanism_audit_20261216/`，简称 P。相应数组目录为 `.artifacts/abc_mechanism_audit_20261216/`，简称 W。网页及 Git 源码含报告、参数、表、日志、图和脚本。数值复算还需要 Release 中的输入和数组。

使用 Python 3.13、NumPy、SciPy、PyTorch 和 Matplotlib。网页渲染另需 Markdown。见[精确版本](requirements.txt)及[设备和种子](data/environment.json)。在解压根目录运行以下命令。已有对应环境时只需后两行。

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r research/abc_mechanism_audit_20261216/requirements.txt
P=research/abc_mechanism_audit_20261216
bash "$P/run.sh" verify
~~~

[统一入口](run.sh)调用[隔离复算](bundle.py)。默认使用 CPU，数学库单线程，拟合按 4 个场求解线程，C2 按 2 个进程。可用 `PYTHON` 变量指向其他已安装依赖的 Python。程序按清单把输入和本次代码复制到新根，调用的所有数值脚本只写新副本。默认 verify 在 W 内建临时副本，完成后回收。保留复算产物或重新计算时给出一个尚不存在的目录。

~~~bash
bash "$P/run.sh" verify "$PWD/replayed_tables"
bash "$P/run.sh" fresh "$PWD/recomputed_study"
~~~

- **verify** 使用封存预测和场回放，重算 A 的三条轨迹、各返回评分与同点汇总，重建 B 的开关命令、回波、界、谱与方向，重算 C1 评分和 C2 阈值、误报、检出，绘制十组图。[本机实跑](logs/verify.log)通过，详见[核验项](check_results.py)。该路径不重做训练或全波建场。
- **fresh** 从相同的已曝光输入复做本轮数值过程，保留原存 A 三法及 Rev-Hop 的历史状态，重做 A1c、只读场回放、同点双精度、位移误差诊断、B 全码与截断、C1 和 C2。它不调用上游研究的批量运行器。原始作业按各分项执行，未再整套执行第二遍 fresh。各设备浮点、时间前缀及绘图时间可有差异。若单批未在 45 秒内走完，只解读 `45s` 的付费前缀，`equal` 为共同次数，`full` 为完整轨迹。
- `freeze_inputs.py`、`add_inputs.py` 和 `b_provenance.py` 记录原工作树内的文稿定位与冻结，复算无需调用。未打包论文 LaTeX、私有任务书、外部计算服务配置或历史整套仿真。网页从 Markdown 经 [render.py](render.py) 生成。`register_study.py` 给出本轮登记过程。

## 观测与证据来源

本轮以原始作者及 Inv_SLAM 项目已公开研究为来源，按已曝光对象做事后分析。实验设计与裁决由 Astra 负责，Sol 协作实现 B1、C1，汇总时重新读取数组、逐件计数和复算。未改论文，未将报告发送给第三方评阅。

|清单|用途|
|---|---|
|[原 160 条观测](data/observations.csv) · [追加 18 条](data/added_observations.csv)|A 含 12 个训练视图及 36 个离线视图。B 为 48 个场矩阵条件。C1 采用 36 条原记录、10 条历史对照。C2 的两个网格共 36 个视图。|
|[派生观测](data/derived_observations.csv)|`abc_lc_20261216` 的 756 个元件与器件条件，`abc_ports_20261216` 的 36 个重放批次。仍分别只有 12 对器件及 1 个模型。|
|[冻结输入](data/input_manifest.csv) · [追加输入](data/added_inputs.csv) · [B](data/B_inputs.csv) · [C1](data/C1_inputs.csv)|档案相对路径、字节数和任务书要求的输入 BLAKE2b-128。不同表允许列出同一原始文件。|
|[原稿图表定位](data/B_provenance.csv) · [复算包文件表](data/manifest.csv)|前者供已有原稿的作者查图表来源。后者按上游输入、实验数组、报告与源码分组，不计文件表自身。|

**上游公开研究**　[A 的 2026-12-16 数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-a-vpd-p0p1-20261216) · [B 的绝对谱和双回波](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-b-absolute-spectrum-20261216) · [C 的干预实验](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-c-interventions-20261215) · [历史五态与器件来源](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tmtt-active-calibration-20261213)。未附带第三方原始器件文件。历史五组为已有级联计算的派生记录。

## 分项追溯

|项|输入与数值入口|先锁定的结果与独立复核|
|---|---|---|
|A1a|[事件顺序](a_paths.py) · [场回放](a_recover.py) · [投影](a_device.py)|W 下 `a/run/trace_*.npz` 与原 A 库 `data/fit`、`data/replay`。由 [a_scores.py](a_scores.py) 以 `states[before]` 为参照，独立核对 `best,idx,x`。|
|A1b|[双精度同点](a_same.py) · [等长](a_length.py) · [曲率](a_curvature.py)|`a/same/` 的 36 个 NPZ 及两带未评分表。双精度和混合精度差异见 [a_precision.py](a_precision.py)、[a_boundary.py](a_boundary.py)。|
|A1c|[配对拟合](a_cpu.py) · [切线](a_device.py)|`a/run/locked.json` 锁定四个拟合批，`predictions.json` 锁定四批留出预测，离线 [评分](a_scores.py)。`fit_` 为完整轨迹，`prefix_` 保留预算，`pred_` 保存各预算波形。|
|B1|[全重算](b_run.py) · [旧截断](b_cuts.py) · [阈值和迁移](b_compare.py)|`b/s1_costs.npz`、`s1_cuts.npz`、各模型的右奇异基及 `cross.npz`。可直接运行 [b_verify.py](b_verify.py)。|
|C1|[生成与拟合](c1_run.py) · [独立评分](c1_score.py)|`c/legal` 仅替换第四态，`c/fits.lock.json` 锁定五路线预测后在 `c/scores` 留存离线数组。判据见[设计](C1_PROTOCOL_ZH.md)。|
|C2|[波形和重放](c2_noise.py) · [逐初值计数](c2_account.py)|`c2/phase0.json` 和 `null.csv` 先于 `phase1.json`。`p_ijkl.npz` 中仅 `training` 为拟合输入，另存求解状态、预测。四位索引依次为频率、噪声、阶段和构型。|

## 计时、异常和保留范围

[计时总表](data/timing.csv)逐阶段列出边界。A 主对照引用原 NVIDIA L4 档案，同机续程用 Apple M4。其余为 M4、24 GB。历史建场、原布局搜索、开发调试、首次缓存和发布均不计入算法比较。不同机器和并发进程的墙钟不能相减或累加成单次研究耗时。

- A 的 [历史与本机回放](data/A_cost.csv)、[同点两带](data/A_same_cost.csv)、[续程](data/A_refresh_cost.csv) 独立计费。原始设备记录中 `first_over_s` 在无超时时曾填入末次提交秒数，汇总表将末次时间单列，未超时记 NA。[两次启动异常与恢复](logs/A_issues.txt)和[四个步差](data/A_precision.csv)保留。外部训练数据传输未获自动审批，未上传训练包。两臂全在本机完成。
- B 的 [耗时](data/B_timing.csv) 含每频全码、投影、绘图和逐码复核。旧最坏码的并列或极近值见 [B1 说明](B_ZH.md)。失败的固定投影比较保留为 [11 项明细](data/B_fixed_nonseparation.csv)。
- C1 的 [分路总表](data/C1_cost_totals.csv) 与 [预估开销](data/C_sweep_cost.csv) 区分算法用时和读数成本。C2 的 [原始计时](data/C2_cost.csv) 只含最终选中起点的试探数，[全部起点](data/C2_all_starts.csv) 为同一批训练波的再次计算，不增加独立重放次数。两个绘图日志去除了本机字体缓存路径。
- 所有决策仅限原先暴露的数字实验。独立计量、实际切换时间、硬件温漂及新对象上的泛化留待单独研究。
