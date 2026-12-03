# Port–Maxwell V3 · 背景估计与跨频无源性

[仿真结果与裁决](RESULTS_ZH.md) · [冻结观测和比较设置](FROZEN_WS1_ZH.md) · [论文正文](ws1_results.tex) · [强非线性表格](ws1_table_viii.tex)

从 Inv_SLAM 仓库根运行下面命令。使用仓库现有的 Python 环境。输入原始路径为 .artifacts/port_maxwell_20261203/report_revision/nonlinear/data/，独立补算的原始路径见本目录 independent_data/。350 MHz 在线候选留在各自的 submissions 目录。进程只读取拟合档案和公开先验，已知仪器参考单独读取裁去 425 MHz 的拟合频率元信息。评分入口确认所有候选已写出后才加载整频留出与材料真值，输出到各自的 scored 目录。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ws1_root="$PWD"
cd .artifacts/port_maxwell_20261203/report_v3/ws1_gls_confounding_passivity
ws1_python="$ws1_root/Gaussian/.venv_nn/bin/python"
"$ws1_python" -B verify_ws1.py
"$ws1_python" -B run_independent_revision.py new prepare
"$ws1_python" -B run_independent_revision.py new fit --workers 3
"$ws1_python" -B run_independent_revision.py new score
"$ws1_python" -B run_independent_revision.py table prepare
"$ws1_python" -B run_independent_revision.py table fit --workers 2
"$ws1_python" -B run_independent_revision.py table score
"$ws1_python" -B verify_ws1.py --additional
"$ws1_python" -B map_confounded_directions.py
"$ws1_python" -B fit_physical_rf.py fit
"$ws1_python" -B fit_physical_rf.py score
"$ws1_python" -B continue_passive_gls.py prepare
"$ws1_python" -B continue_passive_gls.py score
"$ws1_python" -B render_rf_estimation_comparison.py
```

拟合入口复用完整封存的文件对。独立材料生成保留原先给定的两个几何和三个噪声实现。正式预测使用 350 MHz 估计；允许使用五次额外 425 MHz 背景扫描的分支单独记录，始终不使用该频率的目标波拟合网络。所有 RF 参数、材料和噪声为仿真，不是硬件量测。

八工况扩展直接沿用已封存的 `table_viii_matched_submissions/common_input_at_350.npz` 和原两工况评分。从上述工作目录和 Python 环境执行。

```sh
"$ws1_python" -B run_independent_revision.py table_full prepare
"$ws1_python" -B run_independent_revision.py table_full fit --workers 4
"$ws1_python" -B run_independent_revision.py table_full score
"$ws1_python" -B audit_full_matched.py
```

|可复核项目|文件|
|---|---|
|新旧强非线性六方法矩阵|[主矩阵](ws1_table_viii_results.json) · [观察与指标复算](table_viii_provenance.json)|
|同初值和相同 GLS 起点的控制|[追加复算](table_viii_matched_results.json) · [共同初值查验](additional_endpoint_verification.json)|
|同初值的三后端八工况完整比较|[结果与口径](MATCHED_EXTENSION_RESULTS_ZH.md) · [逐项结果](table_viii_full_matched_results.json) · [含立即联合的复算](table_viii_full_matched_audit.json)|
|独立几何与噪声|[指标和轨迹索引](independent_phantoms_results.json) · [指标 CSV](independent_phantoms_results.csv) · [细网物理](independent_data/physical_diagnostics.json)|
|方向空间和材料映射|[方向证据](corrected_material_directions.json) · [材料方向数组](corrected_material_directions.npz)|
|物理电阻 RLC 和可因果传播的例子|[电阻模型与延迟](physical_rf_model_results.json) · [电抗约束与非唯一性](passive_gls_continuation_results.json)|
|两态解析证明|[平方根与损耗条件](APPENDIX_F_CHECK_ZH.md)|
