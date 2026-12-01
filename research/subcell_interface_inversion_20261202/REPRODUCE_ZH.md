# 复现

发布包根目录保留 `research/` 和 `.artifacts/` 的相对位置。后者包含父轮原观测、原细网端口、已冻结像素投影及本轮证据。先从包根运行以下命令。正式 109 点独立 FVM 重放单进程需要约 1–2 GB 内存。墙钟取决于主机和并发，复算时保留同一线程和并发设置以比较历史费用。

实测环境为 Apple M4，Python 3.13.13、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.10.9 和 Markdown 3.11.4。

```sh
python3 -m venv .subcell-venv
. .subcell-venv/bin/activate
subcell_source=research/subcell_interface_inversion_20261202
subcell_saved=.artifacts/subcell_interface_inversion_20261202/run
python -m pip install -r "$subcell_source/requirements.txt"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
```

## 从保存的复数数组复核

前向门使用保存的复数预测，重新计算四个训练与双未见读数。正式线上轨迹中的截止时刻属于实验记录。复算器已经保存的墙钟与训练预测可以直接重选候选。

```sh
python "$subcell_source/judge.py" --forward forward_oracle_moment_frozen r1_q2_m4 \
  --forward forward_oracle_moment_frozen r1_q3_m4 \
  --forward forward_oracle_moment_frozen r2_q2_m2 \
  --forward forward_oracle_compact r3_q2_m1 --blind
python "$subcell_source/figures.py" --out "$subcell_source/figures" --blind
```

## 重做主要计算

以下命令以新目录为输出。请让第一次细网输入整理结束，再启动盲反演。合法线上档只有化名、5% 带噪训练复场、拟合几何、材料盒和噪声说明。五件几何的物料图、真值端口及化名索引用于离线评分。

```sh
subcell_new=.artifacts/subcell_interface_inversion_20261202/replication
python "$subcell_source/study_data.py" --out "$subcell_new"
python "$subcell_source/projected_pulse.py" --out "$subcell_new" --workers 2
python "$subcell_source/time_pulse.py" --out "$subcell_new"
python "$subcell_source/audit_forward.py" --output "$subcell_new/forward_oracle_moment_frozen" \
  --variants 1:2:4 1:3:4 2:2:2 --polarizations TE --shapes shell sparse --modes four_by_four
python "$subcell_source/audit_forward.py" --output "$subcell_new/forward_oracle_compact" \
  --variants 3:2:1 --exterior-h .0625 --polarizations TE --shapes shell sparse --modes four_by_four
python "$subcell_source/audit_forward.py" --output "$subcell_new/forward_oracle_compact_all" \
  --variants 3:2:1 --exterior-h .0625 --modes four_by_four --sample
python "$subcell_source/audit_forward.py" --output "$subcell_new/forward_oracle_compact_isotropic" \
  --variants 3:2:1 --exterior-h .0625 --polarizations TE --modes four_by_four_isotropic
python "$subcell_source/replay_projection.py" --run "$subcell_new" \
  --folder forward_oracle_compact_all --tag r3_q2_m1 --workers 2
python "$subcell_source/preflight_table.py" --run "$subcell_new"
python "$subcell_source/check_forward_gradient.py" --variants 3:2:1 --exterior-h .0625 \
  --output "$subcell_new/forward_gradient_repeat.json"
python "$subcell_source/paired_forward_cost.py" --run "$subcell_new"
```

与发布实验一致的盲运行需要冻结的同一配置和准入回执。直接复现既定分支时可复制发布回执到新输出根目录。命令逐方法计费，追踪完成时刻。保存已有运行时加 `--resume` 的外层入口校验原观测、回执及候选档。同一化名重复执行需要不同输出根目录，或接续一致的已封存候选。

```sh
cp "$subcell_saved/stage1b_release.json" "$subcell_new/"
python "$subcell_source/run_blind.py" --run "$subcell_new" --workers 3
python "$subcell_source/score_blind.py" --run "$subcell_new" --workers 3
python "$subcell_source/judge.py" --run "$subcell_new" --blind
```

输出中 `online/` 保留各法和两个起点的候选参数、原频训练预测、资格、停机与每个预算的选点。 `fine_selected/` 保存独立细网的复场和同尺度材料。 `stage1b_independent.csv` 记录 45 s Born 和常数单起点，以及取两起点已付候选最优时最多 90 s 的表。 `stage1a_online_pulse.json` 保留逐次墙钟、代数残差、起始构造和端口，`stage1a_fine_pulse.csv` 保留同材料在 109 点参考上的投影误差。百分数是相对复场范数。
