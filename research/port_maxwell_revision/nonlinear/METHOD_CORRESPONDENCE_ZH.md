# P0-4 求解器与原作对应核查

W2/本轮的原方程是二维有限孔径端口的电压驱动状态 $J=X(B_V+G_VJ)$，量测端可接真实导纳到波 LFT 或固定 plug-in。下列对应关系审查的是核心算子结构。正式数值采用同一材料盒、Port-Maxwell 接口、相关原波噪声合同及候选审计。

|后端|检查到的原结构|当前代码及对应等级|
|---|---|---|
|DBIM–GN|Chew–Wang 的 DBIM 在当前材料上重算总场与畸变传播，再线性化材料增量。|W2 的 `graft_refinement.py:dbim_gn` 每次物理解、使用同一状态的导数、盒约束 TV–GN 和全波线搜索。属于畸变 Born 雅可比的结构适配，增设的原波似然和夹具交替，以及 TV 子问题、阻尼和停止规则均为本实验实现。|
|TSOM|Zhong–Chen 2009 结合接收算子的截断 SVD 与内部传播的主导右奇异子空间，逐级放宽。陈旭东教材 §6.4.2 区分准确交空间式 (6.70) 与其投影实现式 (6.71)，后者正是原 2009 文献所提出的近似。|W2 的 `deterministic_rank` 与 `InternalSingularBasis` 实际计算 $J_d=V_d\Sigma_d^{-1}U_d^H\widehat{\Delta U}$、$J_a=(I-V_dV_d^H)V_{G,L}a$。对式 (6.71) 的电流空间为结构对应。秩规则保留至多 12/16，可再观测方向仍会被辅助项更新。分段 100/256/400，PCG、盒读出与行前端残差为共同实现。|
|FFT–TSOM|Zhong–Chen 2011 用低频二维傅里叶子空间近似内部 Green 的主导右奇异子空间，教材式 (6.72)。Xu 等 2015 的乘性 TV 是另外一种后续变体。|W2 的 `NativeFourierAPCS` 做四角低频 IFFT 合成及其伴随，配合同一确定电流和接收主空间投影。对 Fourier 电流空间为结构对应，内部 Green 作用仍使用原非循环卷积和端口低秩反馈。正式分裂迭代用 7 步受限 PCG 和固定权重的二次状态残差，原物理审计以加性 TV 选材料。|
|NIE/CIE-I 启发的端口适配|Zhong–Lambert–Lesselier–Chen 2016 的二维 NIE 用移位 Green 与新材料坐标，交替 LS 材料和 Polak–Ribière 共轭梯度辅助电流，逐轮减小辅助量并增加 Fourier 空间。Zhong–Xu 2019 是全矢量三维 CIE-I，另提出电流与材料用不同辅助量的松弛策略。|W2 的 `bounded_cie_readout` 和 `split_step` 通过 $R_\beta=X(I+\beta X)^{-1}$ 重标记状态残差，使用实盒或复无源盒的局部 LS。β 为 0.8、0.4、0.2，使用同一接收及 Fourier 架构、PCG 和原端口候选核验。公式部分为严格等价的标量残差变换。完整反演属于受 NIE/CIE-I 启发的端口适配，具体调度与 2016/2019 原算法有别。|

逐式推导。取 $R_\beta=(I+\beta X)^{-1}X$，要求 $I+\beta X$ 可逆。则
```text
J - R_beta [B_V + (G_V + beta I) J]
= (I + beta X)^(-1) [J - X (B_V + G_V J)].
```
因此当残差为零时，换坐标保留原材料与状态解。一般的有限迭代、近似状态、电流空间投影及带先验优化仍受各残差权重影响。即便 $A=I-XG_V$ 可逆，收缩迭代还需例如 $\rho(R_\beta(G_V+\beta I))<1$。公式等价本身只给零点等价。NIE/CIE-I 证据以同一模型下重解原方程的观测和材料结果交付。

文献合同和来源

- Chew 与 Wang，1990，二维畸变 Born 算法。原论文摘要及书目已从作者单位档案核对，另查共同作者 Y. M. Wang的 1991 年论文第 3.2.2 节。当前适配等级按代码的物理线性化和附加约束判定。[作者单位档案](https://experts.illinois.edu/en/publications/reconstruction-of-two-dimensional-permittivity-distribution-using/) · [DOI](https://doi.org/10.1109/42.56334) · [共同作者论文](https://www.brl.uiuc.edu/Downloads/Wang-PhD-1991/YiminWang-PhD-Thesis.pdf#page=91)
- Zhong 与 Chen，2009，TSOM 原论文摘要及书目，并查 Chen 2018 教材 §6.4.2 式 (6.70)–(6.72)，印刷 pp. 161–164，及 Chen–Zhong–Agarwal 2010 原作者方法综述。教材本地全文为仓库根目录 `Computational Methods for Electromagnetic Inverse Scattering.pdf`。[TSOM](https://doi.org/10.1088/0266-5611/25/8/085003) · [原作者综述](https://doi.org/10.4310/MAA.2010.v17.n4.a6)
- Zhong 与 Chen，2011，FFT–TSOM 的书目由作者发表目录和 DOI 核对。低频投影结构由作者教材和 Xu 等 2015 作者校样核对，后者第 II 节将乘性 TV 与原 FFT–TSOM 分开。[FFT–TSOM](https://doi.org/10.1109/TAP.2010.2103027) · [作者校样](https://renchengsong.github.io/papers/TGRS2329032.pdf)
- Zhong、Lambert、Lesselier 与 Chen，2016，二维 NIE。作者公开全文第 II–IV 节检查了新本构坐标、两种未知量交替求解，以及高对比度例与 Fresnel 的参数表。[作者公开全文](https://www.researchgate.net/publication/296475773_A_New_Integral_Equation_Method_to_Solve_Highly_Nonlinear_Inverse_Scattering_Problems) · [DOI](https://doi.org/10.1109/TAP.2016.2535492)
- Zhong 与 Xu，2019，三维 CIE-I。出版社全文 Eqs. (3)–(5)、(13)–(16) 与 §3.2 界定了坐标、原状态、材料更新和两辅助量的关系。[公开原文](https://www.mdpi.com/2313-433X/5/2/27)

本文的 DBIM、TSOM、FFT–TSOM、NIE/CIE-I 标签均指上表的端口版本。严格论文复现需要复用原论文数据、网格、照明、优化目标及参数，并核对逐例原始输出。
