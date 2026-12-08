# 交接与复现

[主报告](index.html) · [算子与推导](methods.html) · [实验合同](freeze.html) · [完整复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-parasitic-ceiling-break-20261209)

## 冻结输入和数组

|资产|内容|
|---|---|
|`evidence/fit_contract_{te,3d}.json`|每一实验设置及真实采时、热噪声和合法空场偏差信息|
|`evidence/legal_{te,3d}.npz`|合法训练/空场原始复波、名义端接、码、两套空背景端口阻抗、对象 ID|
|`evidence/sealed_{te,3d}.npz`|独立网格物性、清洁与带噪 H1/H2、实际馈路和每挡容差、完整端口矩阵|
|`evidence/acquisition_{te,3d}.json`|来源、原方程、逐物体数值审计、网格偏差，留给离线评分|
|`evidence/predictions_{te,3d}.npz`|封存后的材料候选、H1/H2 原波预测及计分真值|
|`evidence/fit_checkpoints/{te,3d}/`|复现 ZIP 内的原检查点，含拟合原波、馈路、完整散射矩阵和试步费用|
|`evidence/rank_arrays_{te,3d}.npz`|空场及开发件的全波切线、各图案响应及实奇异值，含端接误差与电缆闭合分支|
|`evidence/scored_*.csv`|逐对象、配对、预算和硬件门限，全阵列参考资格在表内|
|`evidence/timing.csv`、`timing_meta.json`|同机三条路径的实际重复计时、分解/RHS、原波、方向差分|
|`evidence/grid_audit.json`|三层网格、双留出和训练空间隔离的独立抽查|
|`evidence/pattern_sensitivity*.{csv,npz}`|高 SNR 短/长码、邻域点与 120 次配对，含相同噪声方向、合法波及候选|
|`evidence/h2_modulation.csv`|H2 总差分、去匹配基线和跨码中心化后的独立复波检查|

合法包的 `<条件>_raw` 第一维对应 `objects`，其余轴为图案、接收、发射。训练矩阵按互易上三角取样，复制得到下三角。封存包的 `truth` 是反演网格的连续介电体胞均值，`truth_fine` 是参考网格胞均值。H1 以两新增模式对四原站模式读出。H2 是相同主阵四主动口的八个新码与 1.12 倍工作频率。标签明确标识采集及方法视图。码、噪声、预算和复测共享独立材料 ID。对象本轮前没有作为任何已归档论文目标使用，公开后按已曝光登记。

旧算子复核使用 `te_loaded_20261206_ellipse_-1_f0.88000_hz208_sp156`、`pmvl3d_pec_near_minus__n11q8` 与 `pmv3p_20261206_open_g12__weak__n4_q5` 的离散合同。源网格读取来自各原登记，旧目标原波主要用于查算子，不计入本轮十二件。

## 从头复跑

在该研究所在工作树根目录执行。推荐 Python 3.13，安装 NumPy、SciPy、Matplotlib、threadpoolctl。公开复现包在同一目录结构附上必需的 Dec 6 `pilot_open_pec.py`。本次实际环境为 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。

```bash
STUDY=research/port_maxwell_parasitic_ceiling_break_20261209
REPLAY=.artifacts/port_maxwell_parasitic_ceiling_break_20261209/replay
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python "$STUDY/acquire.py" --output "$REPLAY/evidence"
python "$STUDY/fit.py" --evidence "$REPLAY/evidence" --work "$REPLAY/checkpoints" --workers 4 --max-nfev 45
python "$STUDY/evaluate.py" --evidence "$REPLAY/evidence" --work "$REPLAY/checkpoints" --output "$REPLAY/evidence" --figures "$REPLAY/figures"
python "$STUDY/rank.py" --evidence "$REPLAY/evidence" --figures "$REPLAY/figures"
python "$STUDY/grid_audit.py" --evidence "$REPLAY/evidence"
python "$STUDY/optimization_audit.py" --evidence "$REPLAY/evidence" --work "$REPLAY/checkpoints"
python "$STUDY/optimization_audit.py" --evidence "$REPLAY/evidence" --work "$REPLAY/checkpoints" --verify-scores
python "$STUDY/h2_modulation.py" --evidence "$REPLAY/evidence"
for round in initial bracket budget120; do
    python "$STUDY/sensitivity.py" --round "$round" --evidence "$REPLAY/evidence" --official "$REPLAY/checkpoints" --output "$REPLAY/evidence"
done
python "$STUDY/plot_short_code.py" --evidence "$REPLAY/evidence" --output "$REPLAY/figures/short_code_3d.png"
# For wall-clock comparisons, run in isolation on one machine:
python "$STUDY/benchmark.py" --output "$REPLAY/evidence" --repetitions 6
```

拟合从已经写完的单对象检查点自动续跑。更改先验、迭代数或数据时使用独立的检查点路径。拟合进程只读取合法 NPZ 和 `fit_contract`。离线评分根据预期日程检查每个完成端点。结果中单列步数上限、停机、计算墙钟和成像门限。图中两维均使用共同对比度色标，三维展示物性真值质心附近的三切面，体积得分来自整个网格。

档案的最小在线工作集为合法 NPZ、合法合同和求解器。材料真值及 H1/H2 由离线评分端保管。报告、代码、封存原波、最终候选和复算表均是复现资产。
