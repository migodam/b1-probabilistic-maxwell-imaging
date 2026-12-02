# 复现与审计

从 Inv_SLAM 根目录运行。全部新数值实验使用 Apple M4 CPU，SciPy 复双精度稀疏／密集求解，NumPy 和 Matplotlib。此轮版本号在 [COST_LEDGER.json](COST_LEDGER.json)。各臂单 BLAS/FFT 线程，病例可并行。计时从训练数据载入开始，结束于在线最后一个实际操作。候选的训练原 VIE 资格要求残差达标并在硬上限前完成。单次求解到下次检查可能跨截止。离线高精度复算和输出另计。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
PY=Gaussian/.venv_nn/bin/python
DIR=.artifacts/isp_xudong_20261203/dir3_em_irwri_tv
~~~

## 冻结输入

- 14 个资格条件、父观测完整 ID 与源依赖掩码从 `.artifacts/operator_fixedpoint_isp_20261202/gate1/data/manifest.json` 和父轮各 `upper*.json` 读取。该目录的 `online/`、`offline/` 分离。先前报告说明从 Dir3、强弱体和官方数据重建折叠的方法。 [Cayley 父轮复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/reproduce.html)
- 解析入口复用父轮 `basin/{slab,cylinder}/observation.npz`、既有解析连续求解和各 169 初值。公开压缩包的 `basin_reference/` 含父轮这部分最小依赖，将参数 `--reference-root` 指向它可独立跑解析部分。 [解析复算与文件格式](basin/REPRODUCE.md)
- 两件 Part 2 探针取 `part2_main_0014__6l` 的 4λ 和 `part2_main_0012__6l` 的 1、3、6λ。使用原测量数组与 96² 共用材料盒，隔开每第六个接收，复用 16 个独立发射；训练带噪，离线三折以对应干净复场评分。父轮已有材料见证分别为 0014 在 4λ 的 DBIM L2 .293、IoU .889，0012 在 6λ 稀续的 L2 .216、IoU .840。两者均是已曝光挑战。 [Part 2 数据与原频复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)

## Gate-0

使用 [开放域报告末尾](gate0_forward/REPORT_ZH.md) 的命令重做直接 PML 和 Huygens 对照。运行目录为本轮 Dir3，令其中的 Python 指向前述环境。两种路线均使用同一入射及材料盒。百万节点直接环的受控分解命令单列。正演摘要每行回读由程序生成的双算子数组，Fresnel 发布输出只保留建模预测和掩码。

~~~sh
"$PY" "$DIR/gate0_truth.py" --out "$DIR/gate0_truth_replay"
"$PY" "$DIR/gate0_truth.py" --source-calibration frozen_air +  --case tm01__d2p5__a360__n10__dir3_lossless --case austria_eps7_400MHz__full_fold +  --out "$DIR/gate0_truth_calibrated_replay"
"$PY" "$DIR/basin_irwri_run.py" --out "$DIR/basin_replay"
"$PY" "$DIR/basin_irwri_run.py" --out "$DIR/basin_replay" --extension
"$PY" "$DIR/basin_irwri_figures.py" "$DIR/basin_replay"
~~~

## Gate-1

~~~sh
"$PY" "$DIR/gate1_run.py" --workers 3 --out "$DIR/gate1/replay_runs"
"$PY" "$DIR/gate1_score.py" --runs "$DIR/gate1/replay_runs" --out "$DIR/gate1/replay_scoring"

"$PY" "$DIR/part2_probe_prepare.py" --out "$DIR/gate1_probes/replay_data"
"$PY" "$DIR/gate1_run.py" --workers 2 --data "$DIR/gate1_probes/replay_data" +  --out "$DIR/gate1_probes/replay_runs" --arms dbim_tv irwri_tv
"$PY" "$DIR/gate1_score.py" --data "$DIR/gate1_probes/replay_data" +  --runs "$DIR/gate1_probes/replay_runs" --out "$DIR/gate1_probes/replay_scoring" --arms dbim_tv irwri_tv
~~~

空气校准与延长外步的对照用 `--arms irwri_air_calibrated irwri_full_wall`，病例为无损认证闭壳、Austria 满／半环、闭壳弱核阳／阴、2001 单柱、2005 Int 2+4。写入单独的跑次目录。离线用同两臂和 `--no-figures` 回算。 `diagnose_air.py` 复放在零材料处的第一轮与随后材料步梯度符号。 `build_tables.py` 从本轮已封存默认路径重建逐案 Markdown 和 JSON 账。

每个在线 `.npz` 包含原始末材 `raw_m`、最终入选 `selected_m`、逐审计 `paid_m`、完成时刻、步号和训练误差。配套 JSON 包含终止原因、原 VIE 调用、因子填充、接收 RHS 数、源缺陷和对偶。离线三折从新解的电流构建，核对训练列和实际复观测掩码。多频汇报既保留逐频，又按 SSE 和参考能量汇总。全量原始实测关键信号仍在父档，公开包包含派生材料、预测审计、图和可执行入口。
