# 复现三维非球辨识实验

## 输入和依赖

从本轮 Release 解压 `nonspherical-trace-reproduce.zip` 到空目录。运行根目录下的 `research/` 入口。需要 Python 3.11+，NumPy、SciPy 1.15+、threadpoolctl、Matplotlib、Markdown。结果使用 macOS arm64 的 CPU 与单线程 BLAS，各母体可并行。先用合法包跑反演。预测冻结后才运行 `score_nonspherical.py`。Release 中发布的已评分母体及原留出包以后属于已曝光数据。

## 复现有限二体的分辨率

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=research/nonspherical_trace_20261208
D=.artifacts/nonspherical_trace_20261208
python "$P/design.py" --out "$D/design-replay.json"
python "$P/ambiguity.py" --out "$D/ambiguity-replay.json"
python "$P/chart_validation.py" --mfs
python "$P/chart_state_check.py"
```

`design.py` 只加载公开锚，`ambiguity.py` 只用公开锚原孔径波做有限调参，额外块用于受控检验。`reference_ambiguity.py` 在同几何上使用独立 Cartesian 电磁偶极传播，复现白化距离；其读取证据和命令列在 [独立参考](DATA_ZH.md)。完整证明的公开薄层例可运行 `python "$P/theory_evidence/thin_layer.py"`。已曝光旧壳近似极限的重放和依赖见该目录 `replay.py`。

## 复现已冻结的四臂和开封前扩展

```bash
python "$P/nonspherical_inverse.py" --jobs 4 --out "$D/replay_fits"
ids=(ns_trace26_n01 ns_trace26_n02 ns_trace26_n03 ns_trace26_n04 ns_trace26_n05 ns_trace26_n06 ns_trace26_n07)
python "$P/enriched.py" --jobs 4 --wall-degree 4 --fits "$D/replay_fits" \
  --out "$D/replay_enriched" --id "${ids[@]}"
python "$P/enriched.py" --jobs 1 --wall-degree 4 --wall-model logratio \
  --fits "$D/replay_fits" --out "$D/replay_logwall" --id ns_trace26_n05
python "$P/score_nonspherical.py" --jobs 4 --fits "$D/replay_enriched" --logwall "$D/replay_logwall" \
  --out "$D/replay_score" --curves --id "${ids[@]}"
python "$P/report_tables.py" --source "$D/replay_score/results.json"
python "$P/figures.py" --results "$D/replay_score/results.json" --fits "$D/replay_enriched"
python "$P/exposed_extra_scan.py" --fits "$D/replay_enriched" --out "$D/replay_extra"
python "$P/score_nonspherical.py" --jobs 3 --fits "$D/replay_extra" --out "$D/replay_extra_score" \
  --id ns_trace26_n03 ns_trace26_n04 ns_trace26_n05
```

`legal/` 仅含复原波和共用配置，`sealed/` 只供独立评分。光用合法包即可产生预测。每一臂的优化回放、停止原因、精确切线、外推诊断、直接因子分解和正/切线 RHS 数均可追踪。回放速度随 BLAS、并发、硬件而异。这里的成本单位是直接因子分解和 RHS。
