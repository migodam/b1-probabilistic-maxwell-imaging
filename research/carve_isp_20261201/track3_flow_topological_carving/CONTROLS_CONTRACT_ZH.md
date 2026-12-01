# 第三线公共合同对照

五臂接同一 `ExactTM`。各臂从共同补偿材料开始，用该材料在当前实际频率审计所得状态作起点。当前公共盒为 `case.lower <= χ <= case.upper`。若观测合同提供公开 ROI，ROI 外为真空。方法不可读真材、未见端口、模拟细网解或用来生成真材的随机种子。只有公共原频审计在 CPU 截止前完成并通过逐源状态门，候选才有资格按原频复场损失加公共弱先验选为端点。

|方法|辅助更新|同空间与自由度|
|---|---|---|
|Hard-CIE|Part 1／TAP 投影 Fourier，逐源 PR+ 和精确二次线长|固定共同可见电流，优化 \\(P_{V}^{\\perp}F\\gamma\\)，公共 ROI 在合成和伴随同时施加|
|Soft-CIE|Part 1 显式可见系数，逐源 PR+ 和同一线长|同一固定可见电流、同一暗区坐标，再允许 \\(V\\eta\\)。自由可见维数为每发的实际截断秩|
|NIE|同一投影 Fourier／同一逐源 PR+，电流本构和材料本构一起降 β|与 Hard-CIE 相同的辅助空间、读出和可见约束。这里是共同合同 NIE2016 适配|
|SOM|Part 1 原 LSIE 单折更新和逐源 PR+，采用共同确定性电流|固定共同可见电流，暗区是公开 ROI 内的<b>全</b>正交补。只配平可见基和盒。该行是共同秩 SOM 适配，Part 1 的原 rank-5 独立约定见来源|
|DBIM/GN|Part 2 式阻尼、活跃盒和截断全波 Gauss–Newton，原频回溯|直接更新实材料；每个 \\(DF[p]\\) 解 \\((I-\\operatorname{diag}(χ)G)\\dot J=\\operatorname{diag}(p)E\\)，通过全波伴随形成 \\(DF^*DF\\)。无独立可见电流坐标，前向解的因子可复用于切向/伴随。此为统一合同的现代 GN 实现|

CIE、NIE 和 SOM 共用从每源真实训练行截取的接收矩阵右奇异向量。完全相同的行 mask 才共享矩阵分解。合成观察取 \\(s/s_{max}\\ge .1\\) 且最多 15 维；实测取 \\(s/s_{max}\\ge 10^{-12}\\) 且最多 5 维。日志保存逐源秩及共同数组 SHA-256。辅助方程从共有的数据确定性电流开始。该电流与共享补偿材料的原物理电流可以不同，原频重算选材采用共享补偿材料的合法原状态作为共同候选。

CIE 材料 β 从 6 到 2 到 0.5，电流 β 固定为 6。NIE 的同一日程作用于电流和材料。以网格和电尺寸计算三档 Fourier 半宽。24² 及以下为 4/6/9，普通中网为 5/7/10，60² 实测为 6/10/16，更大的网格用 \\(\max(5,\lceil L/\lambda\rceil),\max(8,\lceil1.5L/\lambda\rceil),\max(10,\lceil2L/\lambda\rceil)\\)。各档受网格 Nyquist 限制。开方系数变化只作诊断，记录 NIE 首阶段 .01、后两阶段 .001 与 CIE 的 .001 交叉。实际分阶段 CPU 前缀、最多 300 步每阶段、默认每 10 步及及时完成的阶段终点审计。SOM 三段仅用于监控审计进度，其空间、PR 历史和 LSIE 维持连续。DBIM 最多 6 次内 CG，满图每像素单步差最多 .75，四档回溯由公共原频验收。

计费从建立 `ExactTM` 之前的单臂进程计时开始，包含补偿、对照基础构造、辅助更新、线性求解、候选原审计与主机壁钟。已启动并跨过 CPU 门的调用保留真实费用与停机原因。端点由截止前合格候选决定。JSON 同时保留候选进入时间、逐源 RHS、FFT 与分解等原始工作量。对照运行单显式 Mac CPU，不调用 CUDA。用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`，主驱动同时设 `torch.set_num_threads(1)`。依赖 NumPy、SciPy、PyTorch 和项目归档源码。

- `controls_track3.py` 继承 TAP 的 `physics_avl_cie.py`、`gpu_solver.py` 与 `campaign_inputs.py`，以及 Part 1 的 `engine/va_cie.py`、`baselines/classical.py`。
- DBIM 的算法合同取 Part 2 `inverse_physics.py::gauss_newton_step`，传播和候选门换接本轮共有 `carve_physics.py::ExactTM`。原论文复现需另定原材料、阵列、初始化、正则、线搜和停机合同。
- `controls_smoke_common.json` 是 Austria εr=5.5、32²、20 发的一次已曝光、全域／公开圆域配对冒烟，使用每档 14 步、4 步审计、DBIM 5 外步和 2 内步。两种域所有五臂均找到通过审计的改进候选；该次时钟与排名只验证工程入口。
