# 复现 Dir5 的功率成像和 50 Ω 负载切换

[报告](REPORT_DIR5_ZH.md) · [理论](THEORY_PHASELESS_RF_ZH.md) · [协议](PROTOCOL_ZH.md) · [求解器](SOLVER_PROTOCOL_ZH.md) · [交接](CHAT_HANDOFF.md)

实验在 Apple M4 Mac 上执行，只使用 CPU。每个进程限一个数值工作线程。需要 Python 3.11 或更高版本及 NumPy、SciPy、matplotlib、threadpoolctl。原始运行的 Python 与软件版本见在线回执。绘网页另需 Markdown。所有命令将已有证明与重跑目录分开。按保存口径重跑时，把任务复制到一个新输出目录并设置下面的 `run_dir`。

## 直接复算原结果

证据包内包含 16 件新物体及 Austria 六个条件的训练和留出数组、12 件 SRAP 的射频盲输入和留出探针、所有封存材料、逐次在线回执及离线评分。暗室原数据和含有原测量的中间数组保存在本地研究区。外部可从两期 IOP 原作者附件重建，不需要手工转相或读取目标图。已封存的 Fresnel 材料和模型预测随包。 [下载证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir5-phaseless-rf-cal-20261202) · [Fresnel 原件、掩码与评分命令](measured/REPRODUCE_FRESNEL_ZH.md)

```bash
run_dir=.artifacts/breakthrough_20261202/dir5_phaseless_and_rf_cal
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$run_dir/score_synth.py" --root "$run_dir" --workers 3
python -B "$run_dir/score_rf.py" --root "$run_dir" --workers 3
python -B "$run_dir/plot_dir5.py" --root "$run_dir"
```

`SYNTH_PREDICTION_SEAL.json` 和 `RF_PREDICTION_SEAL.json` 列明实际评分候选。`synthetic_results/scores.csv`、`rf_results/scores.csv`、`measured/scores/` 保存逐条件误差和计算账。合成和射频预测从封存材料独立重解，射频主评分用估计的串联漂移和重建材料重算驱动电流。每个量所用的波、归一化和相位参考见报告。双精度验收以 [总回执](INDEPENDENT_DOUBLE_PRECISION.json) 为入口。

## 从冻结观测重新反演

下列命令从已有仓库根目录运行。外置研究区可设环境变量 `DIR5_WORKSPACE` 指向 Inv_SLAM 根目录。完整公开检出内，`rf_solver.py` 依赖同仓库 `research/mimo_invfree_cie_20261201/inverse_physics.py`。回放封存观察不需要重新采集。重做 Austria 和 SRAP 的生成需要其原输入或先取得已发布的相应项目证据。 [MIMO 原始归档和重放](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/reproduce.html) · [初始 Austria 归档生成器](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/top_venue_killtest_20261120)

```bash
run_dir=.artifacts/breakthrough_20261202/dir5_phaseless_and_rf_cal
for mode in total scattered; do
  python -B "$run_dir/run_phaseless.py" "$run_dir"/public_synth/"$mode"/*.npz \
    --out "$run_dir/5a_online/synthetic_$mode" --workers 3 --cpu-budget 12 \
    --arms phaseless_csi phaseless_dbim phaseless_hard_cie phaseless_som \
           phaseless_soft_cie phaseless_soft_cie_amplitude
  python -B "$run_dir/run_phaseless.py" "$run_dir"/public_synth/reference_"$mode"/*.npz \
    --out "$run_dir/5a_online/synthetic_reference_$mode" --workers 3 --cpu-budget 12 --arms reference_dbim
  python -B "$run_dir/run_phaseless.py" "$run_dir"/public_synth/reference2_"$mode"/*.npz \
    --out "$run_dir/5a_online/synthetic_reference2_$mode" --workers 3 --cpu-budget 12 --arms reference2_dbim
done
python -B "$run_dir/run_phaseless.py" "$run_dir"/public_synth/coherent/*.npz \
  --out "$run_dir/5a_online/synthetic_coherent" --workers 3 --cpu-budget 12 --arms coherent_dbim
python -B "$run_dir/rf_solver.py" --cpu 3 --maxiter 44 --workers 3
python -B "$run_dir/rf_solver.py" --cpu 3 --maxiter 44 --workers 3 \
  --arms one_oracle --oracle "$run_dir/rf_inputs/oracle"
```

使用 `synth_data.py --austria <原六条件目录>` 重新生成幅值包与完全耦合点参考反例。使用 `rf_data.py --archive <前轮 MIMO data>` 从封存的 96² Galerkin 全波反馈重新闭合射频电路。`--out` 用新目录保留复现。原 RF 运行按案例旋转六臂顺序，真实漂移路径只在 `one_oracle` 分支读取。不同并发调度下，停止于进程 CPU 截止的候选可能变化，原结果与对应成本保存在证据包。

## 三层双精度复核

Fresnel 数据入口用独立解析器逐行复核，公开原件复算需要按此页提供的两期 IOP 路径保存数据。5A 原频方程、端口 JVP/VJP、精确电流步长和已知接收参考用实际观测核验。5B 另外用独立联立网络和 Maxwell 方程复放不同端口数与负载，评价矩阵分支、原始功率波、噪声传播与外侧不可辨识对。两类封存后留出评分均解独立的细节模型，文件给出原方程残差和在线与离线复场差。

```bash
python -B "$run_dir/review/astra_independent.py" --mimo research/mimo_invfree_cie_20261201
python -B "$run_dir/review/astra_calibration.py"
python -B "$run_dir/review/astra_image_readout.py"
```
