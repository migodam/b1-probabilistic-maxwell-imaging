# 互易端口的两种符号问题与可检验的几何条件

[研究结果](REPORT_ZH.md) · [几何核验](check_geometry.py) · [有限网格对照](JOINT_ZH.md)

用 $n$ 表示端口数，$N$ 表示 $2n$ 阶并联图表，$T$ 为普通转置，$*$ 为共轭转置。复矩阵一律按实向量空间运算，内积 $\langle A,B\rangle=\operatorname{Re}\operatorname{tr}(A^*B)$。互易只给出复对称性。校准的辛约束不能代替能量约束，无源也可能取到无耗边界。以下连续定理分别在可逆图表与严格无源内点上叙述。

## 一、固定倍率复辛校准与离散恢复

### 定理 1　有噪桥图上何时可以锁定真支

设
$$
J=\begin{bmatrix}0&I\\-I&0\end{bmatrix},\qquad
\mathcal C_{-2}=\{N:N^T JN=-2J\},\qquad
F_N(Y)=(AY+B)(CY+D)^{-1}.
$$
这里 $A,B,C,D$ 是 $N$ 的四块。母论文 V8 §2.3–2.4 的电压电流交换贡献负号，波变换贡献 2。固定乘子切片内两元的乘积乘子为 4，所以严格地说 $\mathcal C_{-2}=N_0\mathrm{Sp}(2n,\mathbb C)$ 是复共形辛群的一个陪集。可取 $N_0=\begin{bmatrix}-I&I\\ I&I\end{bmatrix}$，此处上排 $(-I,I)$、下排 $(I,I)$。全群还包含可变的非零乘子。除去这一个复标量后切片复维数 $n(2n+1)$。

设标量标准及对角标号将无噪图表确定到 $N\operatorname{diag}(D_s,D_s)$，$D_s=\operatorname{diag}(s)$，$s_i=\pm1$。要求母论文中的特征分离、逆矩阵和复平方根非退化，且端口排序已经确定。桥的非对角导纳为 $y_{ij}$，在未定向图表中解出的桥读数为 $b_{ij}=s_i s_j y_{ij}+e_{ij}$。权 $q_{ij}>0$，缺边按零处理。定义实对称零对角矩阵
$$
C_b{}_{ij}=q_{ij}\operatorname{Re}(\bar y_{ij} b_{ij}),\quad
W_{ij}=q_{ij}|y_{ij}|^2,\quad
E=D_s C_b D_s-W,\quad
L(U)=\operatorname{Diag}(U\mathbf 1)-U .
$$
若桥图连通且
$$
\|L(E)\|_2<\lambda_2(L(W)), \tag{1}
$$
则边残差平方和对应的 SDP 具有唯一解 $ss^T$，真符号只差整体正负。该条件是确定性的，允许桥误差相关。它适用于经前置求逆和特征分解后的**有效误差**，不可把接收机标称 SNR 直接代入。前置步骤丢失端口标号时，本定理不提供重排恢复保证。

**证明。** 代价 $\sum_{i<j}q_{ij}|b_{ij}-t_i t_j y_{ij}|^2$ 与 $-\langle C_b,tt^T\rangle$ 只差常数。提升并放松秩得到
$$
\max_{X\succeq0,\ \operatorname{diag}X=\mathbf1}\langle C_b,X\rangle,\qquad
\min_{u:\operatorname{Diag}u-C_b\succeq0}\mathbf1^T u .
$$
取 $u=s\odot(C_bs)$。对偶松弛矩阵 $Q_s=\operatorname{Diag}u-C_b$ 零化 $s$，变号后 $D_sQ_sD_s=L(W)+L(E)$。式 (1) 保证它在 $\mathbf1^\perp$ 上正定。原、对偶目标相等，任一最优 $X$ 的值域都在 $\ker Q_s$ 中，故单位对角唯一确定 $X=ss^T$。证毕。

若有误差上界 $|e_{ij}|\le\epsilon_{ij}$，可用 $2\max_i\sum_j q_{ij}|y_{ij}|\epsilon_{ij}$ 控制左侧。更紧的无量纲检验是在 $\mathbf1^\perp$ 上考察 $L(W)^{-1/2}L(E)L(W)^{-1/2}$ 的最小特征值是否大于 $-1$。均匀环边权 $w$ 的基准谱隙为 $4w\sin^2(\pi/n)$。添加正权弦使拉普拉斯半正定增加，重新分配相同导纳总额时没有此单调性。若每条边的实际相关符号都正确且非零，连通已足够，式 (1) 仍可能不满足。两桥并联时先合并复导纳再平方，除非两臂有独立读数。

**在线与离线。** 对候选 $\hat s$ 可以在线检验 $Q_{\hat s}\succeq0$ 及仅一个零特征值。这证明该带噪评分的全局最优性。式 (1) 需要真方向或可信误差界，才将最优性推进至物理恢复。例取错误方向 $t\ne\pm s$，令 $C_b=D_tWD_t$。此时错误解的对偶证书完全成立。若图有 $c$ 个分量，则至少 $2^{c-1}$ 个相对方向产生相同并联训练波。整体变号始终不改变分式图表。接触故障后应使用实际已知的图，未知故障另有模型误差。

**低秩实现。** 置 $X=VV^T$，各行 $v_i\in S^{r-1}$。最小化 $-\langle C_b,VV^T\rangle$ 的梯度为行切投影 $\Pi_V(-2C_bV)$，$\Pi_V(Z)_i=z_i-(z_i^Tv_i)v_i$。沿行切向 $U$ 的 Hessian 为
$$
\Pi_V\big[-2C_bU+2\operatorname{Diag}(\operatorname{diag}(C_bVV^T))U\big].
$$
逐行归一化给出回缩。若二阶驻点的列不满秩，取 $Va=0$ 并沿 $ua^T$ 检验二阶条件，得到 $\operatorname{Diag}(\operatorname{diag}(C_bVV^T))-C_b\succeq0$，因此达到 SDP 最优。一般满列秩点不能据此宣称全局解。实算用环奇偶或小图枚举及对偶证书，必要时做 PSD 锥 / 单位对角 ADMM。没有把低秩局部解当成证书。

### 连续部分的梯度、Hessian 与可行更新

对约束求导，写 $\xi=N\Omega$ 得
$$
T_N\mathcal C_{-2}=N\mathfrak{sp},\quad
\Omega^TJ+J\Omega=0,\quad
\Omega=\begin{bmatrix}P&Q\\R&-P^T\end{bmatrix},\ Q=Q^T,\ R=R^T .
$$
取左平凡化度量 $g_N(NX,NY)=\langle X,Y\rangle$，与 $\operatorname{diag}(D_s,D_s)$ 的右作用相容。算子 $A\mapsto JA^TJ$ 是正交对合，故
$$
\Pi(A)=\tfrac12(A+JA^TJ),\quad
G=\nabla_E f(N),\quad U=\Pi(N^*G),\quad \operatorname{grad}f=NU .
$$
令 $[X,Y]=XY-YX$。因 $\mathfrak{sp}$ 对 $*$ 封闭，$\operatorname{ad}_X^\dagger Y=[X^*,Y]$。将左不变基代入 Koszul 公式得
$$
N^{-1}\operatorname{Hess}f[NX]
=\Pi\{X^*N^*G+N^*DG[NX]\}
+\tfrac12\{[X,U]-[X^*,U]-[U^*,X]\}. \tag{2}
$$
曲率联络项在临界点消失。一般 Hessian 仍含残差二阶项。对 $f=\|r\|^2/2$，残差为白化后的原端口上三角，$KX=Dr[NX]$，采用 $(K^\dagger K+\mu I)X=-K^\dagger r$ 是阻尼 Gauss–Newton 近似。无阻尼、满秩且两个坐标雅可比可逆时，切向最小二乘的物理一阶方向相同。不同坐标的条件数、有限步解、阻尼和回缩仍可不同。

令 $Y^T=Y$，$V=[Y;I]$，$Q=CY+D$ 可逆。由 $V^TJV=0$ 知 $F_N(Y)$ 对称。再用 $N^TJN=-2J$ 得 $A-F_N C=-2Q^{-T}$。直接对分式求导，
$$
D_Y F[H]=-2Q^{-T}H Q^{-1},\qquad
D_N F[N\Omega]=2Q^{-T}V^T(J\Omega)VQ^{-1}. \tag{3}
$$
$J\Omega$ 为对称矩阵。按对角权 1、非对角权 $\sqrt2$ 打包是 Frobenius 等距坐标。于是每个状态只需一次合同变换即可做 Jacobian 乘向量，反传时补上共轭及上三角的伴随。64 口使用此式与 LSMR。物理观测为单向上三角，残差不再乘 $\sqrt2$。

右乘
$$
N(I-X/2)^{-1}(I+X/2),\quad N\exp X
$$
均为回缩，前者要求逆存在。将 $(I\pm X/2)^TJ(I\pm X/2)$ 展开可见二者相等，指数则对 $\exp(tX)^TJ\exp(tX)$ 求导。两者在零点微分均为 $NX$。在上述度量下，精确黎曼指数为 $N\exp(X^*)\exp(X-X^*)$，沿该曲线的体速度满足 $\dot X(t)=[X(t)^*,X(t)]$ 及 $X(0)=X$，即式 (2) 的零协变加速度方程。单指数与 Cayley 一般只有一阶回缩保证。每个试步都重新检验图表分母与原波代价。

## 二、对称圆盘、等距与隐藏端选支

### 定理 2　无损换面保持几何，对角加载保留符号歧义

令 $S=S^T$，$R=I-S^*S\succ0$，$L=I-SS^*=R^T$。切向 $H,K$ 为任意复对称矩阵。取题设归一化
$$
g_S(H,K)=\operatorname{Re}\operatorname{tr}(R^{-1}H^*L^{-1}K).
$$
这是 $-\log\det R$ 的复 Hessian 在对称切空间上的实部，和典范 Bergman 度量至多差整体归一化。由 $d\log\det R=\operatorname{tr}(R^{-1}dR)$ 和 $I+SR^{-1}S^*=L^{-1}$ 即得。其正定性由 $\|H\|_S=\|L^{-1/2}HR^{-1/2}\|_F$ 直接给出。

对波链 $T=[A,B;C,D]$，设 $T^*\Sigma T=\Sigma$，$\Sigma=\operatorname{diag}(I,-I)$，并要求保持互易对称子域，例如 $T^TJT=J$。则 $S'=(AS+B)(CS+D)^{-1}$ 为等距自同构。单纯无损且无互易性假设时，变换未必保留对称子域。需要有效且可逆的散射链表述，隔离端口或降维终止不在定理范围。

**证明。** 记 $Q=CS+D$，$E=A-S'C$。对 $[S;I]$ 配对得到 $R'=Q^{-*} R Q^{-1}$。若 $Qv=0$ 且 $v\ne0$，负的输入不定范数将变成非负，矛盾。由 $[I,-S']T=E[I,-S]$ 与 $T\Sigma T^*=\Sigma$ 得 $L'=ELE^*$。分式微分为 $H'=EH Q^{-1}$。代入迹式逐项消去 $E,Q$，得到 $g_{S'}(H',K')=g_S(H,K)$。对 $T^{-1}$ 同理。证毕。

**哪一种 Fisher 度量。** 令实对称反线性表示
$$
B(S)=\begin{bmatrix}\operatorname{Re}S&\operatorname{Im}S\\
\operatorname{Im}S&-\operatorname{Re}S\end{bmatrix},\qquad
P=(I+B)(I-B)^{-1}.
$$
实零均值高斯协方差 $P$ 正定。$dP=2(I-B)^{-1}dB(I-B)^{-1}$。由 $B(S)^2$ 表示复线性算子 $SS^*$，实迹为复迹实部的两倍，
$$
\tfrac12\operatorname{tr}(P^{-1}dP_H P^{-1}dP_K)
=2\operatorname{tr}\{(I-B^2)^{-1}B(H)(I-B^2)^{-1}B(K)\}
=4g_S(H,K).
$$
这是给定统计嵌入的 Fisher–Rao 拉回。实际 VNA 热噪模型的局部 Fisher 为 $J_{\rm load}^T\Sigma_{\rm noise}^{-1}J_{\rm load}$（实打包），随码、可见端和噪声而变，可能奇异。两阶段材料反演保留后者。

### 梯度与 Möbius 回缩

设 $G$ 是环境欧氏梯度，
$$
\operatorname{grad} f(S)=L\,\tfrac12(G+G^T)\,R,\qquad H=FUF^T,\quad F=L^{1/2}.
$$
代入内积检验即得，$U=F^{-1}HF^{-T}$ 为正交切坐标。取 $U=P_u\operatorname{diag}(d)Q_u^*$ 的 SVD，将奇异值替为 $\tanh d$ 得 $Z$，由 Takagi 分解知 $Z$ 对称且严格收缩。使用
$$
\mathcal R_S(H)=S+F Z(I+S^*Z)^{-1}F^T . \tag{4}
$$
它对应波链 $[L^{-1/2},S R^{-1/2}; S^* L^{-1/2},R^{-1/2}]$，直接相乘满足前述两种保持条件。故式 (4) 落在圆盘内。$Z=U+O(\|U\|^3)$ 给出 $\mathcal R_S(0)=S$、$D\mathcal R_S(0)=I$。代码在此正交架上以标量阻尼解复最小二乘，尺度为法矩阵平均对角。岭作用于原物理上三角，与母基线一致。

**边界不能被消去。** 标量 $s$ 的径向长度为 $\operatorname{atanh}|s|$。Cayley $Y=(1-s)/(1+s)$ 的导数模在 $s\to-1$ 发散而在 $s\to+1$ 趋向 $1/2$。圆盘度量系数 $(1-|s|^2)^{-2}$ 在两端都发散。对有界的欧氏协向量，自然梯度压低边界方向，消除了把任意无损坐标选择当成距离变化的错误。对 $f=(1-|s|^2)^{-2}$，自然梯度仍然可无界。线性衰减 $S\mapsto aS,\ 0<a<1$ 在原点将度量乘 $a^2$，也表明有耗换面没有上述严格等距性。

### 多频判别、符号证书与材料误差

令 $A$ 为主动端，$B$ 为隐藏端，$\Gamma$ 为对角负载。真实加载映射
$$
W_\Gamma=S_{AA}+S_{AB}(I-\Gamma S_{BB})^{-1}\Gamma S_{BA}
$$
满足 $W_\Gamma(DSD)=W_\Gamma(S)$，其中 $D=\operatorname{diag}(I_A,D_B)$，$D_B^2=I$。证明只需用 $D_B\Gamma=\Gamma D_B$。该作用也是定理 2 的等距变换。若某隐藏端与其他端完全解耦，会有非平凡稳定子，商只在自由作用层是光滑流形。各频独立时对称群是逐频直积。即使要求跨频连续，同一固定 $D$ 仍不可排除。无额外定向信息时，两等价代表元在同分布噪声下诱导完全相同的观测分布，等先验二选一的最优错误率为 $1/2$。这对任意 SNR 成立。

本轮以已知极性的阵列模型和低两频共享实材料给高两频提供预测 $P_f$，逐频解
$$
\arg\min_D \|D\hat S_f D-P_f\|_F^2
=\arg\max_{d_A=\mathbf1}\sum_{i<j}d_i d_j\operatorname{Re}(\bar{\hat S}_{f,ij}P_{f,ij}). \tag{5}
$$
互易波以单向上三角为准。将主动端缩为一个正锚，主动至同一隐藏端的系数相加，主动内部常量去掉。这样可直接使用定理 1。12 个隐藏端另做 $4096$ 个符号枚举，避开低秩舍入误差。这里的物理条件来自共享材料、已知端口方向与低频空场锚。等距性本身不会选支。

**一个可计算的误差余量。** 固定 $\hat S$，令 $\mathcal O$ 为不重复的轨道点，$S_0$ 为式 (5) 的唯一解。预测沿任意对称扰动仍保持选支的最大开球半径为
$$
r_*=\min_{T\in\mathcal O,\ T\ne S_0}
\frac{\langle P,S_0-T\rangle}{\|S_0-T\|_F}. \tag{6}
$$
所有轨道点等范数，平分面过原点，由 Cauchy–Schwarz 且沿最小法向可达即证。若已知预测误差 $\|P-S_{\rm true}\|_F<r_*$，旧选支也是真网络的最近代表。若只知道材料误差上界 $b$ 和网格、负载、求解残差的网络误差和 $d$，沿材料段有 $\sup\|D_\chi S\|\le M$ 时可用 $Mb+d<r_*$。未取得该界的算例，SDP 证书只能认证给定预测的选支。离线完整真网络用于核对，不能替代在线上界。

令 $T_d$ 为上三角实、虚坐标重复的符号乘积对角阵，$W$ 为原 Fisher 平方根。换支时必须同时传给材料阶段 $T_d\hat s$ 与 $WT_d$，因为 $J_{\rm load}(DSD)T_d=J_{\rm load}(S)$。有限差 $S(\chi)-D\hat S D$ 未必位于局部线性有效区，故两支的**真实加载波相同**与**固定物理材料的局部二次代价不同**可以同时成立。

## 三、乘积流形的稳定性

取已定向图表与材料允许集内点（盒边界时在给定自由面上）。白化后的目标波线性化写成 $Au+Bv=e$，独立标准为 $Cu=b$，$u$ 为辛坐标增量，$v$ 为实材料增量。$e$ 包含网格偏差、未建模的状态漂移与噪声。设 $\lambda>0$ 为标准权，$K=A^TA+\lambda C^TC$ 可逆，$H=B^TB+R_\chi\succ0$，$R_\chi$ 为材料正则局部曲率，材料先验线性项记为 $p$。消元得
$$
P_\lambda=I-AK^{-1}A^T,\quad
H_\lambda=B^TP_\lambda B+R_\chi,\qquad
H_\lambda v=B^TP_\lambda e-\lambda B^TAK^{-1} C^Tb-p .
$$
固定背景 GLS 的右侧为 $B^T(e-Au_b)-p$，$u_b=C^\dagger b$，左侧为 $H$。若两者共用锚 $u_b$，联合式右侧等于 $B^T P_\lambda(e-Au_b)-p$。故 $0\preceq H_\lambda\preceq H$，且
$$
H_\lambda\succeq(1-\rho^2)H,\qquad
\rho=\|K^{-1/2}A^TBH^{-1/2}\|_2 .
$$
当 $\rho<1$ 时材料解有界，以 $q=e-Au_b$ 记
$$
\|v\|_H\le
\frac{\|H^{-1/2}B^TP_\lambda q\|+\|H^{-1/2}p\|}{1-\rho^2}.
$$
校准吸收部分失配可使分子下降，也可能令材料信息严重退化。精确交替解两个二次子问题时，材料误差传播矩阵为 $H^{-1}B^TAK^{-1}A^TB$（按先图表后材料顺序）；在 $H$ 范数中收缩因子恰为 $\rho^2$，亦即 $1-\lambda_{\min}(H_\lambda,H)$。反过来先材料后图表在图表能量范数有相同因子。$\lambda$ 增大时信息不减。若 $C$ 满列秩，则极限回到固定 GLS。非线性问题只有在分母远离奇异、二阶余项小且局部 Hessian 仍正定时才能延续局部稳定性。交替实算每轮仅各一步 GN，线性收缩因子只能解释慢收敛风险。

一个直接的反例是 $A=B=C=1$、$R_\chi=0$、$b=0$。标准权趋零时有效材料信息 $\lambda/(1+\lambda)$ 趋零，目标观测本身无法分清材料变化和校准变化。若误差是有方向的偏差，联合更新的材料误差没有单调改进定理。两块三维机制试验详见[有限网格结果](JOINT_ZH.md)。

## 与已有工作的关系

- 母论文 Zheng Huijie, *Active Multiport Calibration and Port–Maxwell Inverse Scattering*（项目输入 `port_maxwell_report_v8.pdf`） 式 (5)–(9)、表 7 及[高分辨率原审计](../port_maxwell_highres_3d_benchmark_20261211/REPORT_ZH.md)提供仪器约定与失败案例。
- [Gao、Son、Absil、Stykel](https://arxiv.org/abs/2006.15226)研究实辛 Stiefel 上的优化与 Cayley 更新。这里在固定复倍率方阵上使用左平凡化及原波 Jacobian。
- [Bandeira 的对偶证书推导](https://afonsobandeira.wordpress.com/2013/10/16/robust-synchronization-over-z_2/)和 [McRae 等](https://arxiv.org/abs/2407.13407)给出符号同步及低秩优化背景。本文采用确定性的有符号拉普拉斯扰动界，不外推随机图阈值。
- [Nielsen 的 Siegel 圆盘综述](https://arxiv.org/abs/2004.08160)区分 Siegel–Poincaré 与 Hilbert 几何。这里使用前者的迹度量。新增工作是将两种符号问题分别接到真桥相关量和跨频材料预测，推导误差余量与同一原波上的可复核干预。未主张基础群几何或 SDP 松弛的优先权。
