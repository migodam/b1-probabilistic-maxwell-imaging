# 六法基线合同

要区分三个可检验的现象。BP 的材料来自空气点的一阶成像，原频端口可能揭示线性读出的偏差。SOM、CSI 与 CIE 可在辅助电流中拟合读出，材料重解会暴露相应的状态失配。DBIM 的畸变切线可以预报下降，原正演试步仍可能违背预报。强散射、孔径和噪声的效应通过同材料配对检查。

## 共同物理与费用

只读生成器的在线 NPZ、正演代码和公开材料盒。细网材料、细网无噪端口和留出端口没有进入本基线进程。初始材料是空气，反演用同一观测声明的网格和 Green 核，未知量是逐像素实数 m，χ=(1+0.05i)m，0≤m≤3，支撑取全部公共方域。没有另外施加平滑、TV 或训练先验。DBIM 使用相对 Jacobian 对角尺度的增量阻尼，CIE 使用二维低频辅助电流先验，两者按各机制保留。

各臂在同一 Apple Silicon 主机运行。启动器设置 Accelerate/BLAS 和 FFT 为单线程，互不共享历史端点，在每份观测内循环平移方法执行顺序。每臂在线进程 CPU 上限为 12 秒。回执单列每个进程中共享装置准备的冷启动费用，以及臂内 CPU、墙钟、Green RHS、原端口全波状态、LU 和线性 RHS。壁钟含操作系统调度影响。剩余时间不足以完成一次完整审计时，越界完成的候选保留并标记，线上选根排除该候选。NPZ 压缩和磁盘写入另在求解之后进行。

## 方法及改动

| 方法 | 更新规则和原合同的适配 |
| --- | --- |
| BP | 逐源计算 S*Y，再用 ‖S*Y‖²/‖S S*Y‖² 缩放。用乘了固定复损耗因子的入射场逐像素作实数最小二乘，并截到材料盒，执行一次。它是空气点的线性化成像。逐源尺度依赖读数方向，盒裁剪也使整个输入输出映射具有非线性。保存该材料的 Born 端口与同材料的全波重放。 |
| SOM | 对 S 做薄 SVD，固定 `s ≥ 0.1 s₁` 的带噪确定性电流 Jd，允许全维的正交补。该空间是保留接收模态的零空间，包含被截掉的小奇异值方向。在补空间用逐源 PR+ 和精确二次步长更新数据与 Lippmann–Schwinger 状态双残差，再精确盒读出材料。 |
| CSI | 全域辅助电流，无确定性投影。从可由观测复算的 BP 辅助电流做第一次材料读出。随后依次更新电流和实盒材料。电流更新冻结当时的逐源 χE 入射能量作状态归一，并在对应 0.05 均匀对比的能量处设下限。材料更新沿用这一步的权重做最小二乘。采用逐源 PR+ 二次线步，不采用文献变体的乘积正则。 |
| Hard-CIE | 使用与 SOM 同一带噪 Jd 且每步固定。把有歧义的电流限制在 `(I−VV*)Fγ`。状态残差乘 β/(1+βχ)，每段 β 为 2、1、0.5。三段 Fourier 圆盘的整数频率半径依次为 3、6、10，具有 29、113、317 个输入频率坐标。有效秩可因投影下降。 |
| Soft-CIE | 继承 Hard-CIE 的 Jd、Fourier 坐标、β、逐源 PR+ 和步长，增加自由可见坐标 Vη。端口以软数据罚约束。因而两臂的优化器和弱空间一致，可见块可调性是实质区别。 |
| DBIM | 在当时原频全波背景求实材料的精确畸变切线。共轭关系和互易发送/接收总场给出矩阵无关 J 和 J*。盒约束线子问题以最多 12 次 L-BFGS-B，增量岭为 `0.02 tr(Re(J*J))/P`。按 1、1/2、…、1/32 试原频全波，拒绝残差无严格改善或超出预算的候选。 |

BP 的反投影步骤沿用历史 HC-CIE VL benchmark 的 `core.py::run_bp`。SOM 契合 Chen 的保留/歧义电流分解，CSI 契合 van den Berg 与 Kleinman 的全电流与材料交替。当前实现统一为有损实盒、逐源更新和共同原频审计。CIE 残差沿用 Zhong 与 Chen 的修改对比恒等式，等价于对原 VIE 残差作位置依赖缩放。对固定复损耗，逐像素分式代价的导数是二次多项式，显式比较实根和盒端点给出全局盒读出。Hard 与 Soft 均采用同一 β 的当前阶段更新及固定日程，原文的多段参数、逐源系数开方门与三维结果不直接沿用。DBIM 采用 Chew–Wang 的畸变背景更新，并沿用项目 carve2 的原频下降复核思路。项目本轮直接计算不截断接收切线。 [SOM 原文](https://www.researchgate.net/publication/220051448_Subspace-Based_Optimization_Method_for_Solving_Inverse-Scattering_Problems) · [CSI 原文](https://doi.org/10.1088/0266-5611/13/6/013) · [CIE 原文](https://www.mdpi.com/2313-433X/5/2/27) · [DBIM 原文](https://doi.org/10.1109/42.56334)

每个电流臂最多 72 次材料更新。首次用已公开测量读出，后续交替，初值与迭代均不使用真值。数据项逐源除以该源带噪读数能量，原频审计按整矩阵 Frobenius 误差排序。SOM 与 CIE 用逐源入射能量作基础状态归一。按第 1、每第 6 次、CIE 段末和原始终点，根据当前材料原频重解。DBIM 最多 16 次已接纳更新，逐次保存线子步与每个真实试点的预测/实际下降及接纳原因。所有已完成可行的原频候选（包括 DBIM 已支付但被拒绝的真实试点）均封存。预算内原频复场误差的最小者给出 `selected_m`。材质真值只给独立评分器。短纠偏从各臂已选材料出发，以同一 DBIM 对 25% 噪声的 180°/90°配对最多做三步，使用额外 4 秒 CPU。与主结果分目录保留。

## 重放与字段

```sh
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_sweep --workers 3 --expect 144
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_sweep --workers 3 --mode corrected
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_noise
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_verify --require-main --require-corrected --replay-stops
```

默认取 `.artifacts/tm_information_boundary_20261202/online`。输出在本研究目录的 `baseline_results/main/<观测ID>/<方法>` 与 `baseline_results/corrected/<观测ID>/<方法>`。可用 `--input`、`--output` 与 `--case` 重放指定观测。NPZ 的 `raw_m` 是最后一个有限原始材料端点，`raw_data` 是该材料原频重放，`raw_native_data` 对应方法自身的原始端口预测。所有材料以 y、x 顺序展开，端口按发射、接收顺序。JSON 的 `source_sha256` 标识在线观测。NPZ 的 `candidate_cpu` 给候选审计完成后的 CPU 前缀。用相同 CPU 前缀比较时只能选 `candidate_cpu` 不大于该前缀的已完成候选。应同时报告总预算、原始更新数和实际已审计的阶段。

`dpcs_noise.csv` 从 1%、10%、25% 同方向噪声三联在线数组重建该配对的无噪复场和噪声分量，先检验中档闭合，再度量接收投影噪声及 Jd 分量反演放大。用同一 retained SVD 把已封存辅助电流端口和原频选根端口转为可见电流系数。对比投影漂移与已知噪声方向，避免以漂移大小代替去噪效果。用可见模态与 Fourier 空间的主角计算投影后在 10⁻⁵ 奇异门下的有效秩。此离线机制分解不反馈进线上初始化、排序或迭代。

表 `baseline_diagnostics.csv` 逐端点校验在线观测哈希、候选合法性和最小已付误差选根，另给共同 CPU 前缀和首次辅助/原频失配。对以 `linear_no_descent` 停止的 DBIM，表 `baseline_stationarity.csv` 从端点独立重解并计算归一化原目标在实盒的精确投影梯度，以及三个单向投影步的实际下降。投影梯度结果只涉及付费终点的一阶条件。

首个等待进程在附加多频文件进入同一在线目录时收到停止信号，随后进程池仍执行了一段已排队的 0.5λ 作业。共 15 个相关目录（包括未完成项）转存到 `supplemental_dispatch`，不计入主实验。恢复后启动器只按主尺寸 1、2.5、4、6λ 派发及计数，沿用已封存的 27 份主观测结果。


## Hard-CIE 的 clean-lock 单因素离线反证

在闭壳 tm01 的 4λ、6λ 和 90°、180°共四个 25% 噪声条件，把固定电流里的带噪 TSVD 系数换成由成对观测还原的无噪系数。保留原始 25% 带噪残差、归一化、同一原频物理算子、同一材料空气初值和 12 秒 CPU 上限。初始辅助电流因固定项替换而变，这就是所试的干预。软可见、阈值、Fourier 阶段或状态读出均未变。观察干预是否使真实端口和独立材料指标共同改善，不能将四个条件当成四件物体。该离线干预使用同一视角的其他噪声档提供额外信息，不参与主实验排名。

```sh
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_anchor
Gaussian/.venv_nn/bin/python -m research.tm_information_boundary_20261202.baseline_figure
```

配对端点指标在 `baseline_results/hard_cie_clean_anchor.csv`，原始和原频轨迹在 `baseline_results/clean_anchor`。图中的连续线是辅助端口误差，圆圈是付费的原频材料重解。

四个离线配对均完成 72 次更新。移除确定性电流中的噪声后，辅助端口相对带噪观测的残差上升 0.092–0.164，选根的原频相对残差最大改变量为 0.00226，材料相对 L2 最大改变量为 0.0010。四个条件的选根材料相对 L2 仍为 0.953–0.998。固定块噪声的清除未能消除这件闭壳的失败。
