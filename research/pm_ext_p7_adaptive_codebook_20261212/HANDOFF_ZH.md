# P7 复现与交接

[中文报告](REPORT_ZH.md) · [三维查看器](viewer.html) · [配对表](TABLES_ZH.md) · [GitHub 源码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/pm_ext_p7_adaptive_codebook_20261212) · [带原始数组的 Release](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p7-closed-loop-20261212)

本轮检验了按已采复波更新材料、重算切线并选择下一批三态码的 CL-APM。按冻结合同，24 码没有同时显著胜过随机和空场 D，短时 12、16 码未达到逐件双留出的预定要求。论文引用时请同时交代固定时钟、已曝光合成对象与试步上限。两组对象、频段、逆网格、模型误差和参考时间不同，分开报告。

## 读数和运行

下载 [pm-p7-closed-loop-20261212-replay.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p7-closed-loop-20261212/pm-p7-closed-loop-20261212-replay.zip)。在新目录解压，保留隐藏目录 `.artifacts` 与 `research` 的同级关系。仓库自动生成的 Source code 不带实验归档。静态三维查看器也可从解压目录直接打开，无须启动服务。图表和 Markdown 可离线读。HTML 公式使用 MathJax。

在解压目录或具备相同数据的项目根目录执行下列命令。运行环境为 Apple M4、macOS arm64、Python 3.13.13，依赖见 [requirements.txt](requirements.txt)。安装到独立环境。

```sh
P=research/pm_ext_p7_adaptive_codebook_20261212
python3.13 -m venv .p7-env
export PYTHON="$PWD/.p7-env/bin/python"
"$PYTHON" -m pip install -r "$P/requirements.txt"
P7_OUT="$PWD/replay-score" sh "$P/reproduce.sh" score
```

`score` 只读原始采集与预测，在新目录重算材料、全部原波和留出、真值切线、时间罚损、配对统计与图表。它也会独立重解闭腔预测和决策。结果位于 `replay-score/research/pm_ext_p7_adaptive_codebook_20261212/`。开域默认以原始 SciPy 卷积进行离线信息复算，名义真值切线末位可略有差异，材料和留出评分取同一份封存预测。以下模式各用一个新目录。

```sh
P7_OUT="$PWD/replay-figures" sh "$P/reproduce.sh" render
P7_OUT="$PWD/replay-physics" sh "$P/reproduce.sh" audit
P7_OUT="$PWD/replay-acquisition" WORKERS=5 EXT_WORKERS=2 sh "$P/reproduce.sh" run
```

- `render` 用归档分数和材料重画开域切面、主比较图、总表及交互查看器。开域场图可单独在副本中用 `python3 focus.py --render-only` 及归档 `evidence/focus_*` 重绘。
- `audit` 从隔离的已购前缀重新执行策略，重建开域场图并用原始 SciPy 卷积重新计算每个终点的留出预测。闭腔部分另写到副本 `.artifacts/pm_ext_p7_adaptive_codebook_20261212/cavity_replay/evidence/`。Mac arm64 有 clang++ 时也编译快速核，做差分、候选池和小规模穷举测试。
- `run` 只取上游档案和分离的模拟器输入，重做全部采集与求解。开域在四个频率间并行更新，终局用五个单线程工作进程。闭腔主实验单进程，额外诊断默认两个进程。BLAS 始终限一线程。每次求解单独记录 CPU 和经过时间。不同硬件、并发负载或数值库可改变决策时间、末位、近似并列的码序和非线性反演路径。没有快速核的设备退回原 SciPy 卷积，可能超时或无法按位复现旧前缀。忠实复算已发表数据请使用 `score`。
- 入口会检查新目录，避免覆盖原档。中途退出后，在原副本中设置 `P7_CLONE=1` 并从副本的脚本继续相应阶段。开域求解以完整单端点为恢复粒度，已封存的闭腔作业用其[独立恢复入口](cavity/HANDOFF_ZH.md)。重跑的图表以新 CSV 为准，说明性报告正文保留原实验的文字。生成本地 HTML 可用 `"$PYTHON" "$P/render_site.py"`。

## 观测与访问范围

[父档完整 ID](evidence/source_ids.csv) · [本轮逐码序列和完整 ID](evidence/codebooks.csv) · [实验手册](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/)

1. 研究材料由 Inv_SLAM 的高分辨率三维研究和高 Q 寄生研究生成，旧研究已见真值与分数。开域用 `pm_highres3d_20261211` 中六件物体的两档带噪测量、空场、名义码、24³ 细网裸网络、器件扰动及配对 H1/H2。闭腔来自 `pm_highq_parasitic_20261209_closed_modal` 的 12³ 训练网络和旧 20 码读数，热噪方向来自 `pmpc09_3d` 的四主动端 60 码记录。有关联的旧 ID 合计 54 个。
2. 旧固定码序无法直接评价新开关。开域 `instrument.py` 在模拟器端对指定码做负载消元，叠加按采集序号、通道和本臂驻留缩放的历史噪声。`archive` 保留原带噪数组。闭腔 `cavity/prepare.py` 从旧数组构建分离的训练模拟器和预测几何。父档保留不变。
3. 开域查询族 `pm_p7_open_20261212` 有 276 个 ID，逐条对应 `.artifacts/pm_ext_p7_adaptive_codebook_20261212/legal/<key>.npz`。文件内 `codes`、`y`、`sigma` 分别为三态码、四频 K 组 4×4 带噪复波和单实分量噪声。控制器仅接收当前前缀。`x_history`、`post_before`、`post_after` 与 `gains` 可重放暂态。`pred/` 和 `long/` 保存终局、各段试步、物理残差、训练预测与 H1、H2。
4. 闭腔查询族 `pm_p7_cavity_20261212` 有 300 个 ID。`cavity/public.npz` 为名义输入，`instrument.npz` 为训练仪器，`oracle_only.npz` 只限先知，`prediction_geometry.npz` 给合法预测几何，`scoring.npz` 只供离线评分。`cavity/predictions/` 和 `cavity/extended/` 保存各次终局。封存是代码路径和文件清单的逻辑隔离。复现包同时包含评分所需真值，不能据此宣称保密挑战赛。
5. 逐码 CSV 共 9,504 行。`acquisition` 从 1 开始，`pool_index0` 从 0 开始，`states` 按母程序寄生端顺序列出。`decision_round=0` 包括各静态码与前八码，正数为闭环轮次。母本原码可能不在随机池内。先知没有线上使用资格。延长反演复用同一测量，故不重复登记新的观测 ID。

## 证据与代码

|要复核的量|主要文件|
|---|---|
|预先指定的比较与超时|[开域](FREEZE_ZH.md)、[闭腔](cavity/FREEZE_ZH.md)、[开域补充](EXTENSION_ZH.md)、[闭腔补充](cavity/EXTENSION_ZH.md)|
|闭环实现和先知边界|[策略](oed.py)、[采集循环](acquisition.py)、[仪器](instrument.py)、[闭腔策略](cavity/core.py)|
|每轮的物理审计与费用|[开域 168 轮](evidence/decisions.csv)、[闭腔 120 轮](cavity/rounds.csv)、[开域前缀复验](evidence/causal_check.json)、[闭腔复验](cavity/audit.json)|
|每个开放场材料和留出|[主 276](evidence/objects.csv)、[预设 36](evidence/long.csv)、[追加 60](evidence/additional.csv)、[终点检查](evidence/endpoint_checks.csv)、[追加终点检查](evidence/additional_endpoints.csv)|
|每个闭腔材料和留出|[四臂 240](cavity/objects.csv)、[等驻留 60](cavity/empty_pad.csv)、[延长 60](cavity/extended.csv)、[追加终点检查](cavity/extended_audit.json)|
|连续材料、门限体积、错误区域|[统一终局](final_fit.py)、[开域评分](evaluate_open.py)、[闭腔评分](cavity/score.py)、[独立开域复算](check_endpoints.py)|
|聚焦和决策价值|[场量](evidence/focus_maps.npz)、[逐轮区域](evidence/focus_rounds.csv)、[闭腔场量表](cavity/field_metrics.csv)、[信息预算](evidence/information_budget.csv)、[延迟求根](latency.py)、[码本互换](evidence/crossed_books.csv)|
|统计复现|[比较代码](compare.py)、[逐件两档](evidence/paired_individual.csv)、[汇总](evidence/paired.csv)、[删一敏感性](evidence/leave_one_out.csv)、[闭腔延长](cavity/extended_contrasts.csv)|
|数值资格与失败|[快速算子](green12.cpp)、[差分与直接式](evidence/operator_checks.csv)、[小集合穷举](evidence/math_checks.json)、[候选池计时](evidence/batch_check.csv)|

每组 `h1_`、`h2_` 同时保留 `clean` 和 `noisy`。`rms` 是复均方根误差，`relative` 的分母为相应原波范数，`contrast_relative` 的分母为相应波减空场的范数，`over_sigma` 按复热噪标准差归一。`iou_30` 和 `volume_ratio_30` 的阈值均为 .30，开域在细格，闭腔在反演格。`fit_s` 与 `predict_s` 分开，`end_to_end_s` 加入该次排程及超时，排除离线装配、仿真器和评分。延长试步重新付反演和预测成本，无需再次采样。

Mac 与 i9 的过时限试排在包内 `overload_mac/` 和 `overload_i9/`，闭腔 300 ms 的超时试验在 `cavity/timeout_030/`。这些失败没有进入正式比较。正式原始时间、封存清单和逐臂记录按原相对路径保存。下一轮最有区分力的检查是用新材料验证跨网格模型校准，并在**预先给定**的实时控制器时延下重新采集。将原轨迹的空等事后分给积分只说明延迟敏感性。
