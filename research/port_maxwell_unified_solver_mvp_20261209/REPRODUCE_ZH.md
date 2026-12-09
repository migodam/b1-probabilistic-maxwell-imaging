# 复现与交接

[总报告](REPORT_ZH.md) · [求解器逐件结果](RESULTS_ZH.md) · [台架规程](MVP_HARDWARE_ZH.md) · [跨实验总账](MASTER_LEDGER_ZH.md) · [数据与源码发布](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-unified-solver-mvp-20261209)

## 取数和恢复

从同一个工作根解开发布中的三个包，保留 `research/` 和 `.artifacts/` 的相对布局。`source-crossover-and-circuit.zip` 含新源码、父项目复现所需的物理入口、冻结训练与独立评分输入、固定切线和台架计算产物。`online-endpoints.zip` 含同机在线端点、真计时轨迹和共同原波。`independent-blind-waves.zip` 含独立 H1/H2、细网恢复波和连续材料评分数组。

公开算法依赖 Python 3.13、NumPy、SciPy、threadpoolctl 和 Matplotlib。台架网络需要 scikit-rf。独立 3D 波评分可在 CPU complex128 上复算。在原项目已核验的 Apple Metal 环境可沿用原评分器的 Metal 校正与 complex128 残差。所有在线墙钟与固定切线均在单线程 CPU 路径记录。重计用时要在新的项目内输出目录执行，以免复用已封存端点。使用同一个求解器配对目录取齐 12 秒和 20 秒。

## 求解器复算

```sh
study=research/port_maxwell_unified_solver_mvp_20261209
data=.artifacts/port_maxwell_unified_solver_mvp_20261209
py=python3

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

"$py" -B "$study/crossover.py" --out "$data/crossover"
"$py" -B "$study/run_campaign.py" --out "$data"
"$py" -B "$study/run_campaign.py" --out "$data" --lane noise --noise-levels mid high \
  --methods zero_tight4 classic pf pf_gated --pec-grids 14 20
"$py" -B "$study/score_solver.py" --out "$data" --workers 4
"$py" -B "$study/verify_solver.py" --out "$data"
"$py" -B "$study/analyze_solver.py" --out "$data"
"$py" -B "$study/figures.py" --in "$data"
"$py" -B "$study/result_tables.py" --out "$data"
```

单一个在线进程进行实际采集以外的反演计时。多进程只用于独立离线评分。选定单个已知母体可使用 `--cases`。在同一配对目录的 12 秒与 20 秒，不重复累计同一轨迹的用时。

运行冻结配置用 `python3 -B "$study/standard_solver.py" --show` 查看选臂。去掉 `--show` 即实际运行。用 `--families pec --pec-grid 20` 限定到单 PEC 扩展，或以 `--exact` 重放同正规方程的 Woodbury 参考。规范运行默认写入本轮数据目录的 `standard/`，保留基准端点。

| 产物 | 核查入口 |
|---|---|
| `training_packets`、各预算子目录中的在线 NPZ 和 JSON | 合法目标带噪波、原档、噪声重放方向、原波预测、材料和真实完成时刻。 |
| `linear_trace` 与 `history` | 内层方法、预条件、自由坐标数、实化通道、实际线性步数与残差。12 秒只含已付线性步和边界中的步骤；实际父运行的末尾耗时、超时量和原波审计按预算独立保留。 |
| `vector_scores` 及 `tm/scores` | 原独立评分器的波、形状参考、细网末两级和各项误差。噪声重放始终保留原 H1/H2，另把同档人工噪声评分单列。 |
| `crossover` | 计时维度、真实正规残差、盒裁剪前后方向差、每次墙钟与已曝光图表输入。 |
| `solver_results.csv` 和 `solver_summary.json` | 全部逐件数据、每预算同体对照、达到同一训练目标的用时对照和 EIV 留一结果。 |

## 台架与总账

按[器件链接与台架复算](MVP_HARDWARE_ZH.md)取得厂包并运行两阶段。原生网络重新接入在当前电路数据中可复查。A、B 的模拟模型和拟合均已归档，现场仪器扫频与制造交付仍由实物验收给出。

```sh
"$py" -B "$study/hardware_summary.py"
"$py" -B "$study/ledger_build.py" --current "$data/solver_results.json" --hardware "$study/MVP_BENCH.json"
uv run --with markdown --with latex2mathml python -B "$study/render_site.py"
```

报告按实际父观测、档位和独立对象记录，V5.1 原始表、实验 1 至 4 的历史数据与本轮端点可从机器可读账本追溯。图、表和装置参数的本轮版本附在报告页与数据发布。
