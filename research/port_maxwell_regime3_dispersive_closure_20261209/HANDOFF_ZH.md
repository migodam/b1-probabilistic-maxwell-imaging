# Regime III 结果复现与交接

[主报告](REPORT_ZH.md) · [实验合同](FREEZE_ZH.md) · [独立复核](INDEPENDENT_REVIEW_ZH.md) · [原始任务](ORIGINAL_REQUEST.md) · [原始数组及独立复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-regime3-dispersive-closure-20261209)

## 冻结来源

- 电路使用实验 4 的 `pmhw09_n2_dut1` 到 `pmhw09_n2_dut3`、`pmhw09_n4_dut1` 到 `pmhw09_n4_dut3`。离线加量盒、分布线、端口约定、带噪基准和事实上的分支报告均复用。来源为 [实验 4 固定版本](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/620bc311f4be0b7183483d56b8b8b669a61b3ff9/research/port_maxwell_hardware_bench_20261209)。
- 三维使用 `pmpc09_3d_01` 到 `pmpc09_3d_06`、原 6³ 反演空间、9³ 数据空间、原 H1/H2 盲轴和 K30 码。4.00 GHz 仅改变物理缩尺和配置的电路元件频率。来源为 [单 PEC 公开代码和数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-parasitic-ceiling-break-20261209)。
- 两个父目录只读。材料与裸网络均为数值孪生。新增配对波、重复噪声、角落、浸入夹具诊断及参数括区均未增加独立器件或材料。登记可查询 `pmr3c09_n2`、`pmr3c09_n4`、`pmr3c09_3d`。

## 原始资产

|资产|主要索引|
|---|---|
|原始双／三臂复波、母噪声、局部和整带候选|Release ZIP 内 `.artifacts/port_maxwell_regime3_dispersive_closure_20261209/` 的 `<端口>p_dut<号>_<臂>_<积分>x_original.npz`，轴依次是测扫、频点、接收、发射。后续共同协方差、跨频强制换支、两组新噪声和器件偏角另存同目录。|
|尾部的逐频测量、复预测、母噪声会话、分支诊断|同一压缩包的 `tail/` 含六件 NPZ；源目录 `evidence/tail_*.csv` 含留一的阈值与 ROC 采样。|
|PCB 进入全波的复波和材料|`imaging/` 的 `imaging_legal.npz`、`imaging_sealed.npz`、`imaging_characterized_control.npz`、`fit/*.npz` 与 `imaging_predictions.npz`。噪声模式、工况、材料、图案、开关态、接收、发射按合同注明。`imaging_bracket/` 保存小步进重放。|
|逐个物体的独立评分和裁决|`evidence/imaging_objects.csv`、`imaging_conditions.csv`、`imaging_thresholds.csv`，以及 `evidence/imaging_bracket/` 中相同三个文件。实验 4 的原始带宽参照和三维前代基准均在 `evidence/pcb_reference_*.csv`。|

材料拟合只打开合法原波和属于该方法的独立表征文件。离线评分才读裸网络、材料、未拟合的端接挑战和 H1/H2。扩展角落和细括区都在同批上标为重放。

## 从头复算

解压复现包到任意用户目录，保留 ZIP 的相对目录。ZIP 自带脚本所调用的父电路与父 Maxwell 源码以及需要的冻结数组。以下是本轮 Python 3.13.13 的入口。拟合按每件和工况写检查点，可在同一合同中断点续跑。更改物理或先验应使用新的输出路径。

```bash
STUDY=research/port_maxwell_regime3_dispersive_closure_20261209
python3.13 -m venv .venv-regime3
. .venv-regime3/bin/activate
python -m pip install -r "$STUDY/requirements.txt"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1

python -B "$STUDY/branch_history.py" --workers 3
python -B "$STUDY/branch_study.py" --workers 3
python -B "$STUDY/branch_followup.py" --mode paths --workers 3
python -B "$STUDY/branch_followup.py" --mode robustness --workers 3
python -B "$STUDY/branch_common_gls.py" --workers 3
python -B "$STUDY/branch_noise_replay.py" --workers 3
python -B "$STUDY/branch_report.py"
python -B "$STUDY/branch_verify.py"
python -B "$STUDY/theory_audit.py" --with-roots

python -B "$STUDY/tail_run.py" --ports 2
python -B "$STUDY/tail_run.py" --ports 4
python -B "$STUDY/tail_tangent.py"
python -B "$STUDY/tail_score.py"

python -B "$STUDY/pcb_reference.py"
python -B "$STUDY/imaging_model.py"
python -B "$STUDY/imaging_audit.py"
python -B "$STUDY/imaging_fit.py" --workers 4
python -B "$STUDY/imaging_score.py"
python -B "$STUDY/imaging_figures.py"
python -B "$STUDY/imaging_bracket.py" --workers 3
python -B "$STUDY/imaging_slices.py"
python -B "$STUDY/render_report.py"
```

从已包含 `fit/` 的 Release ZIP 出发，可直接运行评分和绘图。比较耗时时要计入支路扫数、每扫驻留和状态切换。电路孪生基准积分只规定噪声幅度，未代入实物 VNA 的总采时。三维每个 `Native 5+1` 条件为 30 码 × 6 状态 × 2 发射源，共 360 源访问。脚本的优化墙钟与这些虚拟采集次数分别记账。

首件复测先记录同驻留下的板上 \(p/q\) 表征、实际旁路和尾部。柜内三维加载须跟随板上同一参考面，H1 新站和 H2 的新频新码须另外采集。台架读取完全沿用实验 4 的来路。 [实验 4 实物规程](../port_maxwell_hardware_bench_20261209/sop.html)
