# D-CIE 研究交接

二维主实验裁决为 **NO-GO**。纵向加权降低腔内虚假对比度的平均幅值，同时提高界面误差并丢掉 E-CIE-I 在 3 个观测上的匹配闭腔。当前三维成果止于相容守恒制造算例，Track D2 闭壳盲队列保持在预设推进条件之外。 [二维报告](REPORT_ZH.md) · [完整复现](REPRODUCE_ZH.md)

## 从哪份数据接续

- 主队列是 `d_cie_flux_te16`。独立物体为 `dfi26-001` 至 `dfi26-016`，观测 ID 为 `物体__full|half__n05|10|20`。同一物体的六个读数条件配对。 [数据族登记](registry/COHORTS.csv) · [完整观测登记](registry/OBSERVATIONS.csv)
- 用 `data/train` 重放盲优化，用 `data/offline` 复核几何和未见端口。原频审计的有限候选和开始/完成时间在 `results/online`。场量和平板相容测试可从项目源码直接重生。 [完整脚本和数组路径](REPRODUCE_ZH.md)
- 主要输出是 `results/evaluation/metrics.csv`、物体配对区间、原物理费用、两套独立核验与 16 张介电图册。36² 试验继承四个 ε=8 物体的主队列噪声数组，只有逆网格改变。 [二维报告](REPORT_ZH.md) · [36² 的评分](results/grid36_evaluation/metrics.csv) · [冻结结果下载](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/d-cie-flux-inversion-20261201)

## 物理结论的适用范围

$r_D$ 与 $\beta=1$ 的 E-CIE-I 逐项相同。研究核验的额外机制是格点纵向残差度量。标量介电面积平均和矢量积分离散都会影响高反应性样本的端口。本轮的守恒面通量代码可以给出开放域原频的 2D 和 3D 小规模正演解、相同电流和精度界限。用于未知界面的整套相容盲反演仍需把同一面通量空间、周期边缘、真实 Green 近邻元与材料正则放进共同对照。 [理论和谱反例](THEORY_ZH.md) · [面通量原型](compatible_flux_audit.py) · [算子登记](registry/OPERATORS.csv)

三维后续基线来自 `hc_cie_d2_vector`。闭壳属于 SRAP `srap_vector_00–02`，使用 24³ 参考、12³ 逆网格。共同独立端口由 4 个未见发射位置、4 个未见接收位置逐双极化组成，共 64 个复数读数。二维是否推进三维按预先冻结的界面、空腔和形态条件判定。 [Track D2 三维基线](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_large_scale_20261130/track_D/sub2_interleaved_hardware/vector/)
