# 从端口加载特征模到材料可检秩与反馈上界

[主文](REPORT_ZH.md) · [特征模计算及数值证书](modal/MODAL_ZH.md) · [全态与有限扰动判别](ceilings/BOUNDS_ZH.md) · [点源反证](surface/CALIBRATION_ZH.md)

**结论及量词**　固定电磁几何、线性化点、允许的终端、功率、噪声和驻留后，可以约束任意码本在材料域的可检秩。改变几何可越过这个上界。该命题不约束任意非线性先验的平均图像误差。辨别给定一对材料是另一命题，本文用有限幅度的全波差给出算法无关的判别界。以下采用 $e^{+j\omega t}$，$T$ 表普通转置，$*$ 表共轭转置，距离以 3 GHz 波长为单位，端口实参考阻抗 $Z_0=50\,\Omega$。

## 1　电流、端口功率与低秩扰动

PEC 边界用三角形 Galerkin RWG 表示。内边基函数已除以边长，面上 $f_n=\pm(r-r_{\rm free})/(2A)$，系数即穿边总电流。核 $G=e^{-jkR}/(4\pi R)$。记 $L_{mn}=\iint f_m\cdot f_n'G$，$C_{mn}=\iint(\nabla_s\cdot f_m)(\nabla'_s\cdot f'_n)G$，$M_{mn}=\int f_m\cdot f_n$。在开片外边界无流出，分部积分得

$$
Z_s=jk\eta L+\frac{\eta}{jk}C+R_sM,\qquad Z_s^T=Z_s.
$$

每个馈隙的定向穿边求和构成实矩阵 $B^T$。令 $i=B^Tj_s$，对任意虚电流，端电压做功 $i^*v=j_s^*Bv$，故电压试探向量正是 $Bv$。戴维南电源与端接满足 $v=v_g-L_k i$。代入裸金属方程得

$$
(Z_s+BL_kB^T)j_s=Bv_g,\qquad
\Delta Z=B_p\Delta L_p B_p^T,\quad
\operatorname{rank}\Delta Z\le \operatorname{rank}B_p\le N_B .
$$

固定驱动时仅有八个寄生列变化，换接时把负载移走和 50 Ω 源阻迁移都计入，最多十二列。可用任意互易耦合 $L^T=L$，无源要求 $(L+L^*)/2\succeq0$。本次离散的片阻为正，$M$ 正定，因此总实功率度量正定。理想无耗闭腔或内部谐振奇点不能直接沿用这一可逆性。

## 2　加载特征模、简并与成像域场积

以每频第一个实际码为参考，$Z_s+BL_0B^T=R+jX$。对实对称 $R^{-1/2}XR^{-1/2}$ 正交对角化，再左乘 $R^{-1/2}$ 得 $U$，从而

$$
XU=RU\Lambda,\qquad U^TRU=I,\qquad U^TXU=\Lambda .
$$

功率含耗散与端口交付功率。只用远场辐射内积将改变此基。写 $T=U^TB$，$\Delta L=\Delta R+j\Delta X$。在参考特征坐标下，带载铅笔是

$$
\Lambda-\lambda I+T(\Delta X-\lambda\Delta R)T^T .
$$

把 $\Lambda-\lambda I$ 提出，用 $\det(I+AB)=\det(I+BA)$ 得特征多项式正比于

$$
\det(\Lambda-\lambda I)\,
\det\!\left[I+(\Delta X-\lambda\Delta R)T^T(\Lambda-\lambda I)^{-1}T\right].
$$

在原根处必须先消极点。对简单根，把扰动乘以实参数 $t$ 后求导，左乘 $u_m^T$。由 $u_m^TX=\lambda_m u_m^TR$ 消去 $u'_m$，再用 $u_m^TRu_m=1$，得

$$
\lambda'_m=(B^Tu_m)^T(\Delta X-\lambda_m\Delta R)(B^Tu_m).
$$

对 $d$ 重根，将特征向量写成 $U_d a+O(t)$ 并投影到原简并子空间。相同消项给出 $T_d(\Delta X-\lambda\Delta R)T_d^T a=\lambda'a$。原子空间内满足 $T_d^Ta=0$ 的至少 $d-\operatorname{rank} T_d$ 个方向对这组端口完全解耦，任意负载下仍保持该根。挪动连接只改变列权重，固定馈口跨不过零重叠。改变导体几何会同时改变 $U,B$ 及成像域场。

给定源选择矩阵 $P_k$，令 $D=(I+j\Lambda)^{-1}T$。若 $j_s=UC$，则 $C=D(2\sqrt{Z_0}P_k-\Delta L T^TC)$。将右端写成 $D Y$，代回求 $Y$，即得

$$
C=D(I+\Delta L T^TD)^{-1}2\sqrt{Z_0}P_k,\qquad
H=g F U C,\qquad
S=g^2(I-\sqrt{Z_0}P_k^TT^TC).
$$

$F$ 含成像域三分量电场及体元体积平方根，$g$ 为单程幅度。以上保留全部模态。几何搜索可以直接对相同算子的端口消元形式求导，选中后用全阶特征模逐码复算。未用逐几何的特征值跟踪近似替代场。

## 3　开路约束、体积反馈和精确导数

令 $A=Z_s^{-1}$，$Z_p=(B^TAB)^{-1}$，$J=ABZ_p$，$A_o=A-JB^TA$。直接相乘得 $B^TJ=I$，$B^TA_o=0$，且 $A_o=A_o^T$。$A_o$ 表示附加源存在时保持所有端口电流不变的电流响应。$q=jk/\eta$，$D_\chi=\operatorname{diag}(\chi)\otimes I_3$，体极化记作 $p=D_\chi e$。金属方程 $Z_s j_s=Bv+qF^Tp$ 左乘 $B^TA$，先求 $v=Z_pi-qJ^TF^Tp$，再回代得 $j_s=Ji+q A_oF^Tp$。由 $e=Fj_s+G_0p$ 得

$$
E_0=FJ,\qquad G=G_0+qFA_oF^T,\qquad
E=(I-GD_\chi)^{-1}E_0,\qquad Z=Z_p-qE_0^TD_\chi E .
$$

$E$ 各列是单位物理口电流响应。任一物体在一频只需计算一次 $Z,E$。任一码电流及复波为

$$
I_c=2\sqrt{Z_0}g(Z+L_c)^{-1}P_c,\qquad
S_c=g^2I_4-g\sqrt{Z_0}P_c^TI_c .
$$

互易给 $G^T=G$。对 $E$ 求导得 $dE=(I-GD_\chi)^{-1}G\,dD_\chi E$。合并直接项，使用 $I+D_\chi(I-GD_\chi)^{-1}G=(I-D_\chi G)^{-1}$，便有

$$
dZ=-qE^T dD_\chi E,\quad
dS_c=\tfrac12 I_c^T dZ I_c,\quad
\partial_{\chi_p}S_{c,ab}=-\tfrac q2 (EI_c)_{p,a}^T(EI_c)_{p,b}.
$$

最后一步用 $dK^{-1}=-K^{-1}dK K^{-1}$ 及 $K=K^T$。两个端点均含单程插损。体积分方程以等体积球自项和中心点非对角项近似，缩到非零列后仍包含多次散射。[曲面分支](surface/METHOD_ZH.md)把 $p$ 换为介质面上的电流与磁流，按外、内核切向连续条件建立 PMCHWT 块。对任意可逆的内部块 $D$，由 $Cj_s+Du=0$ 解出 $u=-D^{-1}Cj_s$，故金属端块变为 $Z_s-KD^{-1}C$，加载依旧是 $BL_cB^T$。磁流符号、两侧法向和数值迹使用该分支的实装约定。

## 4　强回波、镜像和有效秩

设模场为 $\phi_m$，端口参与系数为 $a_{mc}$。材料雅可比的每一行是 $\phi_m^T\phi_n$ 各体元分布的线性组合，系数为 $a_{ma}a_{nb}$。只含 $p$ 个独立复模场时，一频最多有 $p(p+1)/2$ 个复场积，对实材料给出至多 $p(p+1)$ 个实方向。可见若单个高响应模占优，增大其幅度会放大已有场积，至多留下两个实方向。形式上对 $A=A_1+E_r$ 且 $\operatorname{rank}A_1\le2$，奇异值极小极大原理给出 $s_3(A)\le\|E_r\|_2$。这一陈述不要求高 Q 必然单模，也不等同于高 Q 必然降秩。

对原腔关于 $z=0$ 的反射 $\mathcal R$，竖带电流参考方向同步反号。$Z(\mathcal R\chi)=(-I)^TZ(\chi)(-I)=Z(\chi)$，故任意固定在这些带上的负载序列都不能区分镜像。对称工作点求导，$J\mathcal R=J$，所以 $J(I-\mathcal R)=0$。材料空间中的奇方向被消去。镜像材料导致完全相同的观测条件分布，按历史生成的自适应下一码也具有同分布。以此归纳可得任何反馈时长下的不可分辨性。几何倾斜、错高和顶壁偏移可解除简并，实际收益仍取决于可测场积。

## 5　把局部反例变为全码上界

以实材料扰动 RMS 为 0.1 建立噪声坐标。对 $n$ 个体元定义 $J_{fc}$ 为十个独立复上三角导数实虚纵拼、乘 $0.1\sqrt n/\sigma$ 后的实矩阵。总矩阵 $A$ 将各块乘 $\sqrt{w_{fc}}$ 再堆叠。$s_i(A)\ge1$ 只表示指定右奇异方向的线性化位移达到一倍噪声标准差。

**第三档的新增部分。** 对一个被动端口 $i$，阻抗扰动 $H_i=\operatorname{sym}[(Ze_i+\ell_ae_i)(Ze_i+\ell_be_i)^T]$，其中 sym 表示转置平均。因 $e_i^TP_c=0$，有 $I_c^T(Ze_i+\ell_a e_i)=(\ell_a-\ell_{ci}) I_c^Te_i$。二档情况下总有一个因子为零。八个复方向在给定满秩条件下对应 16 个实歧义。对二态材料导数的右零空间内三态可见部分取正交基 $V$。单位方向至多达到

$$
\sqrt{20}\max_c\|J_{3,c}V\|_2 .
$$

由逐项上界和 $\sum w=20$ 立即得到。同一 $V$ 换几何检验与各自重算 $V$ 的问题不同。具体零空间容差、行秩与有限两点见[全态分析第 1 节](ceilings/BOUNDS_ZH.md)。

**可检总数。** 令 $M=A^TA$。任取实对称 $0\preceq D\preceq I$，在 $M$ 的谱基中记其对角元为 $d_i$。因为 $d_i+(1-d_i)\lambda_i$ 是 $1$ 与 $\lambda_i$ 的凸组合，

$$
\begin{aligned}
r_1 &\le\sum_i\min(1,\lambda_i)\\
&\le\operatorname{tr}D+\sum_{f,c}w_{fc}\operatorname{tr}[(I-D)J_{fc}^TJ_{fc}]\\
&\le\operatorname{tr}D+\sum_f K_f\max_c\|J_{fc}(I-D)^{1/2}\|_F^2 .
\end{aligned}
$$

该界逐路径成立，右端也界住期望信息矩阵对应的可检秩。码依赖过去读数时，条件似然得分是鞅差，各时刻得分的交叉期望为零，策略本身在已给历史下与未知参数无关，故期望信息恰为条件信息之和的期望。全扫描的可行证书即可排除超界，不要求对偶寻优全局收敛。[数值细节](modal/MODAL_ZH.md)包含共用 Q 连续区间的逆算子余项界。所有穷举界均在双精度离散模型上计算。

**主动到隐藏残差迁移。** 令未测导数为 $H$，$A=U\Sigma V^T$，留取过阈的 $V_+$。对线性残差 $r=A\delta x$ 有

$$
H\delta x=T_\tau r+H(I-V_+V_+^T)\delta x,\qquad
T_\tau=HV_+\Sigma_+^{-1}U_+^T.
$$

第一项受 $\|T_\tau\|_2\|r\|$ 约束，第二项取决于弱子空间及估计误差。Frobenius 范数衡量单位白噪声的均方传播。该等式不含非线性余项，不能单凭主动秩预测未测波增益。

## 6　先知、反馈及可制造电路的边界

给定方向 $v$ 令 $b_c=\|J_cv\|^2$，两种校准功率为 $p_c$，目标为 $\bar p$。若 $b_c\le u+t^T(p_c-\bar p)$ 对所有码成立，乘非负权后相加得 $\sum w_cb_c\le Ku$。要求对每条自适应路径配平时逐条成立，若仅总体平均配平则对应期望界。S3 可在非 3 GHz 频带用 $16\cdot3^8=104\,976$ 个电路。等回波功率容差须计入平面截距。

若存在已知方向类别 $j$，最优静态策略需对 $\operatorname{avg}_j b_{jc}$ 作上述优化，先知可对每个 $j$ 先优化再取平均。两者之比给出 $G$ 的上限。一个可执行前缀加分类后缀的平均信息给下限。要求 SNR 翻倍需信息比至少四倍。这里的任务、先验与可用码集合都要一致。条件 KL 散度对给定两点仅需把 $b_c$ 换为全波均值差的白化平方范数除以二，再用条件密度的链式法则。由此绕过局部切线近似。错误概率需另算，见[有限扰动一节](ceilings/BOUNDS_ZH.md)。

**独立于局部 Fisher 量的两点界。** 等先验高斯均值差最大白化长度记作 $D$。把观测投影在均值差方向，其余分量与类别无关。任一码的较短投影都可由最大长度投影乘长度比后补独立高斯噪声模拟，从而逐次模拟任意依赖历史的同预算策略。等长时隙 $K$ 下最优正确率为 $\Phi(\sqrt K D/2)$，总驻留的结果可由细分高斯增量得到。加入配平约束时这仍是放松上界。

本工作以经典 [RWG 基函数](https://doi.org/10.1109/TAP.1982.1142818)及[导体特征模](https://capmimo.ece.wisc.edu/capmimo_papers/th_xmodes_conducting.pdf)为基础。端口低秩更新和广义特征值扰动是工具。可反驳的新增结果是同一 RWG 口和噪声合同上的全码排除证书、跨几何越界、可选通的有限幅度正例与无地址反例。
