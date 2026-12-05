# Port–Maxwell 反演配对交接

[中文综合报告](index.html) · [逐物体结果](per-object.html) · [复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-inversion-bench-20261206)

## 资料来源和读出

- TM 复用报告 V3 紧凑阵列、独立材料和 W2 v2 的封存带噪数据，根路径为 Inv_SLAM 的 `.artifacts/port_maxwell_20261203/`。同一场景的 425 MHz 数据和真值仅在评分阶段读取。旧代码和观测的定位见[报告 V3 发布入口](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-revision)及其 `report_v3/REPRODUCE_ZH.md`。
- TE 旧格有平面波但没有可直接复用的负载观测。两件合成母几何、全波端口、掩码和材料数组见新复现包。3D 复用原 PEC 腔的 `cavity_inputs.npz`、`cavity_contract.json` 和评分分档，出处为[矢量先导发布](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vector-pilot-20261206)。
- 结果表中 `material` 是每一数据组自己的主材料相对误差。TM 为 96² 上的分段延拓，TE 为独立连续样点积分，3D 为已知支持的张量 Frobenius 比。`held_native` 用该臂自己的预测映射，`held_common` 用统一完整的物理映射。`held_space_native` 在 TM 是软件隐藏的 350 MHz 端口，在 TE 是未使用物理位置。3D 的 `held_both` 是同时留发与收的三条通道。避免跨行混用。
- `g_mvp` 是实际应用体域传播矩阵或 FFT 算子所处理的 RHS 总列数。`rhs_fwd`、`rhs_adj` 记线性求解列，`lu` 记材料因子分解。它们是独立费用。`gate_` 列来自同一物体、同一检查点，同时通过相对参照终点的材料和留出 5% 余量。空列表示未在保存的审计网格中达到门槛。

## 复现命令

在 Inv_SLAM 根运行，使用已有含 NumPy、SciPy、Matplotlib、threadpoolctl 的 Python。Windows GPU 重放额外需要 PyTorch 并沿用现有 XINAN 租约。所有示例输出写到本轮目录。

```sh
study=research/port_maxwell_inversion_bench_20261206
run=.artifacts/port_maxwell_inversion_bench_20261206
python=Gaussian/.venv_nn/bin/python

"$python" -B "$study/tm.py" fit --workers 3
"$python" -B "$study/tm.py" fit --family w2 ind --calibration-isolation --workers 2
"$python" -B "$study/tm.py" score --workers 3

"$python" -B "$study/replay_loads.py" prepare --sealed "$run/tm/sealed" --output "$run/tm_loaded_matrices.npz"
"$python" -B "$study/replay_loads.py" compare --input "$run/tm_loaded_matrices.npz" --output "$run/tm_load_replay_cpu.json" --repeats 7
python3 -B "$study/stage_gpu.py" --wait 240

"$python" -B "$study/te2d/run.py"
"$python" -B "$study/te2d/run.py" --inverse-grid 24 --out "$run/te2d/refine_n24"
"$python" -B "$study/te2d/profile_trial_reuse.py"

"$python" -B "$study/vector3d/run_vector3d.py" fit
"$python" -B "$study/vector3d/run_vector3d.py" score
"$python" -B "$study/vector3d/mesh_intervention.py" fit
"$python" -B "$study/vector3d/mesh_intervention.py" score
"$python" -B "$study/vector3d/plot_vector3d.py"

"$python" -B "$study/summarize.py"
```

复现包含评分后的配对表、全部审计轨迹、终点材料及矢量原始合成波。本轮首次掩码失败在 `tm/failed_first_mask/`。现有冻结输入恢复优先按各原发布包的路径放置。完整重跑到现有输出时已封存 TM 臂会复用，可指定新的 `--out` 目录重测。所有物理结论需要分别追到对应对象与观测 ID。后续扩大算力前，优先做拟合与评分双网格的同一原波误差门。
