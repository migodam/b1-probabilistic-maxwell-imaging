# Phase-Flow 的复现入口

将本轮 ZIP 解压到 Inv_SLAM 的 `.artifacts/`，在完整 Inv_SLAM 根目录执行。Mac arm64 使用 CPython 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、threadpoolctl 和 mpmath 1.3.0。全程使用 Mac CPU。闭合的墙钟候选与阵列在资料包内，改变主机负载时，重新计时可能改变可到达的迭代深度。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
BIN=Gaussian/.venv_nn/bin/python
S=.artifacts/isp_xudong_20261203/dir1_phaseflow_sdri
G="$S/gate1"
~~~

|既有输入|工作区位置和来源|
|---|---|
|平板与圆柱的连续解析观测、Green 矩阵、资格 JSON| `.artifacts/operator_fixedpoint_isp_20261202/basin/{slab,cylinder}/observation.npz` 与同目录资格文件。[Cayley 父轮资料包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/operator-fixedpoint-isp-20261202)|
|闭壳、Austria、弱靶与各 Fresnel 折| `.artifacts/operator_fixedpoint_isp_20261202/gate1/data/{online,offline}/`。先按父轮复现各文件的来源和上界。原始 Fresnel EXP 在 `research/delegated/a2_literature/data/`，独立空场拟合入口来自 Part 1。[父轮数据装配](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/reproduce.html)|
|四件 6λ／96² 的固定训练折、原复测量与既有端点| `.artifacts/part2_tap_ready_20261202/inputs/paired/` 和 `.artifacts/va_cie_tap_20261201/part2_large_scale_engine/dataset_multiband/`。密疏 DBIM 历史材料位于同一 Part 2 的 `results/inverse_r07/6_96/`。[Part 2 来源](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/) · [TAP 折装配](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/part2_tap_ready_20261202/reproduce.html)|

## Gate-0

保存原包作为原始证据。复算已封存终点只需运行两个离线评分程序。重新计时时，将默认 `basin/` 复制到独立复放目录，或给 `basin_run.py` 指定新 `--out`、再给 `basin_score.py` 指定对应 `--source`。Astra 的独立复算对封存的默认目录运行。

~~~sh
"$BIN" "$S/gradient_check.py"
"$BIN" "$S/astra_check_phaseflow.py"
"$BIN" "$S/basin_run.py"
"$BIN" "$S/basin_score.py"
"$BIN" "$S/astra_check_gate0.py"
"$BIN" "$S/basin_diagnose.py"
~~~

`audits.npz` 每条轨迹是墙钟、进程 CPU、原频相对复场误差、两个材料参数及阶段号。阶段 0 是变换臂的初始化，1 是变换阶段，2 是退火，3 是原始 DBIM。经典 DBIM 的原始轨迹统一记阶段 3。独立连续场与材料评分保存在 `metrics.csv`，原支出保存在 `costs.json`。η=.02/.15 的敏感度仅用 200 ms，输出到 `basin/diagnostic/`。

## Gate-1

按同一物理收发 ID 核对原复散射数组、掩码与训练空场。生成仅含观测 ID、频带、上界状态和计时的在线登记。正式 Group 1–3 的单进程顺序与本轮一致。对照包括四个无边的 Fresnel 单频诊断和两个未过上界的 Austria εr=4 诊断。

~~~sh
"$BIN" "$G/audit_inputs.py" --restore-empty
"$BIN" "$G/run_gate1.py" --execute
"$BIN" "$G/run_gate1.py" --execute --include-diagnostics
"$BIN" "$G/score_gate1.py"
"$BIN" "$G/summarize_gate1.py"
"$BIN" "$S/astra_check_gate1.py"
~~~

Part 2 各上界按以下顺序复放。在线阶段四个独立对象并行，同一对象的方法按冻结次序串行，单 BLAS 线程且逐臂 75 秒。受保护的在线脚本只读资格键和训练视图。

~~~sh
"$BIN" "$G/part2_gate1.py" qualify
"$BIN" "$G/part2_gate1.py" archived --case part2_main_0013__6l --case part2_main_0014__6l
for n in 0012 0013 0014 0015
do
    "$BIN" "$G/part2_gate1.py" online --case "part2_main_${n}__6l" &
done
wait
"$BIN" "$G/part2_gate1.py" score
"$BIN" "$S/astra_check_part2.py"
"$BIN" "$G/observe_shadow.py"
~~~

评分时从每一臂保存的原频审计池重选并确认墙钟，独立重解同一原 VIE 后在 `source_only`、`receiver_only`、`double` 三个不交折评分。实测历史另外存储的 `joint_physical` 保持来源。两频汇总先加复误差平方和与观测能量，再开相对范数。弱核幅值来自冻结的区域权重，同色标图和逐频表保留 raw 与 selected。

~~~sh
"$BIN" "$S/summarize_phaseflow.py"
~~~

复现包保留本轮代码、平板与圆柱的计时轨迹、最终 Gate-1 各方法材料与付费回执、离线评分和图。官方实测原始空场及历史大型观测按上述来源和条款恢复。预演回执在本地保留，账本分别列出。 [账本](COST_LEDGER.json) · [逐案结果](GATE1_CASES_ZH.md) · [主报告](GATE0_GATE1_REPORT_ZH.md) · [交接](CHAT_HANDOFF_ZH.md)
