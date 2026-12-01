# 复现 50 Ω 加载阵列与盲预警

[中文报告](index.html) · [工程交接](handoff.html) · [数据登记](REGISTRY.md)

从 [完整复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/mimo-leakage-boundary-20261201/mimo-leakage-boundary-20261201.zip) 解压到空目录。根下的研究目录还含本轮所需的旧 `DiskGreen`、加载探头源码和历史回归数组。新代码导入旧源和旧数组时只读。实验在 Mac 的 Python 3.13、NumPy 2.5.3、SciPy 1.18.1 上运行，限制 BLAS 为单线程。更新库可能改变局部优化终止点的最后若干位。

~~~bash
python3 -m venv .venv-mimo
PY="$PWD/.venv-mimo/bin/python"
STUDY="$PWD/research/mimo_leakage_boundary_20261201"
"$PY" -m pip install -r "$STUDY/requirements.txt"
cd "$STUDY"
~~~

## 首先复算保留的结果

~~~bash
"$PY" -B -m diagnostic.online results/calibration.npz results/test_observed.npz /tmp/mimo-blind-scores.npz
"$PY" -B review/audit_diagnostic.py
"$PY" -B review/audit_gate1.py
"$PY" -B review/audit_gate2.py
"$PY" -B review/audit_oracle.py
"$PY" -B review/audit_transfer.py
"$PY" -B review/audit_attack.py
"$PY" -B -m diagnostic.plots
~~~

在线入口所需的两个文件是 `calibration.npz`（公开标定）与 `test_observed.npz`（匿名读数）。阈值是 `results/threshold_frozen.json` 的 `fixed_cutoff`，仅从 12 件开发装配获得。加 `--threshold` 会另外输出先于开封的判决记录。真值、组和污染等级只在离线评分文件里。盲测试网络使用直接八链。第 1 关的 8 个留出设置与第 2 关每频的一个耦合留出设置是各自的采集协议。

## 从材料生成真实加载读数

下列命令针对当前解压目录重写运行结果。为保留随包基准，建议另解压一份进行完整重放。

~~~bash
"$PY" -B simulation/gate1.py all
"$PY" -B simulation/gate1_audit.py
"$PY" -B simulation/gate1_calibration.py

"$PY" -B -m diagnostic.collect calibrate
"$PY" -B -m diagnostic.collect dev
"$PY" -B -m diagnostic.online results/calibration.npz results/dev_observed.npz results/dev_scores.npz
"$PY" -B -m diagnostic.evaluate dev
CUTOFF=$("$PY" -c 'import json; print(json.load(open("results/threshold_frozen.json"))["fixed_cutoff"])')
"$PY" -B -m diagnostic.collect test
"$PY" -B -m diagnostic.online results/calibration.npz results/test_observed.npz results/test_scores.npz --threshold "$CUTOFF"
"$PY" -B -m diagnostic.evaluate test

"$PY" -B simulation/gate2_transfer.py
"$PY" -B simulation/noise_propagation.py
"$PY" -B simulation/gate2_virtual_spread.py
"$PY" -B simulation/plot_receiver.py
"$PY" -B -m diagnostic.collect refine
"$PY" -B -m diagnostic.refine_high_contrast
"$PY" -B -m diagnostic.plots
~~~

公开标准件成本单列在 `results/calibration_summary.json`。主扫每个装配包含 20 档和两个重建 Green 算子的频点，读数共 22 发每档。耗时不等于仪器驻留。高对比复支的 128² 正演和攻击的高分辨率复拟合耗时较长。校准和网格对照不增加独立样品计数。

## 对抗、条件界与全频反例

~~~bash
"$PY" -B theory/rlc_witness.py
"$PY" -B theory/conditional_bounds.py
"$PY" -B theory/joint_refit.py --steps 90
"$PY" -B theory/polish.py --steps 45
"$PY" -B theory/profile_local.py
"$PY" -B theory/final_receipts.py
"$PY" -B theory/refinement.py 64 --steps 18
"$PY" -B theory/refinement.py 64 --steps 35 --resume
"$PY" -B theory/refinement.py 96 --steps 12
"$PY" -B theory/refinement.py 96 --steps 50 --resume
~~~

共同外层重拟合每档保存原波和互阻抗两种目标及对应的候选。全原波和全部附加载荷采用固定材料复核。文件名和实际使用的旧材料、波、算子在 [数据登记](REGISTRY.md) 可查。恢复原档案时，附带的旧文件仍沿用各公开来源的版本，主先验和评分路线见 [父研究复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_material_compensation/reproduce.html)。

若只重建网页，运行 `"$PY" -B render_site.py`。机器可读图源和逐级试验在同一附件，网页为中文可读版本。
