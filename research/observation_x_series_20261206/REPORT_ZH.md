# 2D TE 与 3D Maxwell 的观测驱动重整化 X-Series

2026-12-06 · 定理、反例与合成矢量端口见证

**采用强材料锚点上的观测投影逆级数。** 数值上，以局部退极化匹配和可检验的负虚移位预条件原 VIE。逆解在白化后可辨识的材料子空间上匹配数据，用二、三阶逆系数或带正则的精确残差求解消除局部多重散射。该方案允许锚点的经典 Born 级数发散。它的局部效果由耗散余量、畸变后接收灵敏度与锚点预解式共同控制。

**三项裁决。** 复移位有精确的欧氏收缩判据，正虚移位在被动条件下会削弱该判据。暗空间投影的谱半径可以升也可以降。全阶相消成立于冻结的可辨识观测上，同一个物理材料逆映射的泰勒半径由其解析奇点决定。

## 1. 核心定理与引理

### 引理 1 · TE／3D VIE、自项与被动符号

令背景 $\epsilon_b,\mu_b>0$，$k=\omega\sqrt{\mu_b\epsilon_b}$。采用 $e^{-i\omega t}$，定义无量纲张量对比 $X=\epsilon/\epsilon_b-I$，归一化极化电流 $J=XE$，物理极化电流为 $-i\omega\epsilon_b J$。在二维中令 $\partial_z=0$，采用 $(E_x,E_y;H_z)$ 的 TE 约定。三维保留三个电场分量。对每一发射，$F$ 是同一加载合同的无目标入射场。后面将各发射并成列。

由 $\nabla\times E=i\omega\mu_b H$ 及 $\nabla\times H=j_s-i\omega\epsilon_b(E+J)$ 得

$$
(\nabla\times\nabla\times-k^2I)E=i\omega\mu_b j_s+k^2J.
$$

令 $\Phi_k$ 满足 $(-\Delta-k^2)\Phi_k=\delta$ 及出射条件，二维为 $iH_0^{(1)}(k|x|)/4$，三维为 $e^{ik|x|}/(4\pi|x|)$。利用 $\nabla\times\nabla\times=\nabla\nabla\cdot-\Delta I$ 和旋度消去梯度可直接验证

$$
(\nabla\times\nabla\times-k^2 I)(k^2I+\nabla\nabla)\Phi_k=k^2\delta I.
$$

事实上，左乘 $k^2 I\Phi_k$ 给 $k^2\delta I+k^2\nabla\nabla\Phi_k$，左乘 Hessian 给 $-k^2\nabla\nabla\Phi_k$。因此均匀背景中的 $G_{\mathrm{oc}}$ 是核 $(k^2I+\nabla\nabla)\Phi_k$ 的出射卷积在目标域的限制。

对任意光滑测试函数 $\varphi$，$\partial_j\Phi_k$ 局部可积。分布 $\partial_i\partial_j\Phi_k$ 作用于 $\varphi$ 是 $\lim_{\varepsilon\to0}-\int_{|x|>\varepsilon}\partial_j\Phi_k\,\partial_i\varphi$。在穿孔域积分分部，其内边界外法向为 $-n$，故得 $\lim_{\varepsilon\to0}[\int_{|x|>\varepsilon}\partial_i\partial_j\Phi_k\,\varphi+\int_{|x|=\varepsilon} n_i\,\partial_j\Phi_k\,\varphi]$。局部渐近 $\partial_j\Phi_k=-n_j/(|\mathbb S^{d-1}|\varepsilon^{d-1})+o(\varepsilon^{1-d})$ 给出边界极限 $-\delta_{ij}\varphi(0)/d$；这里非对角积分由反射为零，各对角积分相同且总和为 $\varphi(0)$。因此

$$
G_{\mathrm{oc}}=\operatorname{p.v.}G_0-L_d,\qquad
L_d=\tfrac1d I,\qquad d\in\{2,3\}.
$$

这里 $G_0$ 是非零偏移的并矢核，$L_d$ 是该排除体约定的接触项。方形／立方排除体同样由反射、坐标置换得到标量张量，由 $\operatorname{tr}(\nabla\nabla\Phi_0)=\Delta\Phi_0=-\delta$ 确定迹为一。一般排除体需同时改主值和接触项。离散动态自项仍要积分，已含自项的离散 $G$ 不能再次减去 $L_d$。[Yaghjian，1980](https://doi.org/10.1109/PROC.1980.11620)

在接受端同一物理量纲下，$G=G_{\mathrm{oc}}-B_{\mathrm{port}}U_b C$ 可包含电压端口的加载修正。以下代数只使用同一已校准的 $(G,F,S)$。需要耗散不等式时，设材料 $\operatorname{Im}_H X=(X-X^H)/(2i)\succeq0$，并要求 $\operatorname{Im}_H G\succeq0$。后一符号源于无驱动增量背景的 Poynting 恒等式。置入测试极化电流，时间平均外流功率加上背景与端口耗散等于 $-\frac12\operatorname{Re}\langle-i\omega\epsilon_bJ,GJ\rangle=\frac{\omega\epsilon_b}{2}\operatorname{Im}\langle J,GJ\rangle$，其中 $\langle u,v\rangle=u^H v$。左端非负给出该条件。实际离散应检验其能量符号，尤其是近似加载、近边界正则与校准误差。差分导纳矩阵本身不承担这个能量条件。

用 $n$ 个胞元及 $d$ 个分量，$N=dn$，$J,E,F\in\mathbb C^{N\times n_s}$，$G,X,B\in\mathbb C^{N\times N}$，$S=S_{\mathrm{rx}}\in\mathbb C^{m\times N}$，$Y=SJ\in\mathbb C^{m\times n_s}$。$X$ 是局部 $d\times d$ 块对角矩阵。$B$ 始终是移位，$B_{\mathrm{port}}$ 始终是端口耦合。$^T$ 为代数转置，$^H$ 为共轭转置，$A^{-H}=(A^{-1})^H$。互易张量用 $X^T=X$，耗散用 $X^H$，二者可同时成立。体积或质量权重先用 $M^{1/2}$ 吸收进状态坐标，以下 $2$ 范数才是相应能量坐标的欧氏范数。各发射列按 Frobenius 范数计。互易 Galerkin 的 $G^T=G$ 不隐含 $G^H=G$，也无需假定 $S=F^T$。

### 定理 2 · 非交换重整化与精确谱判据

设 $A=I+XB$ 可逆，$C_B=X(G+B)$。令

$$
R_B=(I+XB)^{-1}X=X(I+BX)^{-1},\qquad T=G+B,\qquad
K_B=A^{-1}C_B.
$$

则 $J=X(F+GJ)$ 当且仅当 $J=R_BF+K_BJ$。用户给出的乘序 $(I+BX)^{-1}X$ 在 $[B,X]=0$ 时可用。局部各向异性一般应保留上式的乘序。

**证明。** $(I+XB)X=X(I+BX)$，且 $\det(I+XB)=\det(I+BX)$。后一个等式由对 $\left[\begin{smallmatrix}I&X\\-B&I\end{smallmatrix}\right]$ 分别消去非对角块得到。两侧乘逆矩阵即得两种正确写法。原式两侧加 $XBJ$ 得 $AJ=XF+C_BJ$。乘 $A^{-1}$ 得到迭代式，逆向乘 $A$ 再减 $XBJ$ 即复原。因而 $I-K_B=A^{-1}(I-XG)$。同理 $I-R_BB=A^{-1}$，解 $(I-R_B B)X=R_B$ 得 $X=(I-R_B B)^{-1}R_B=R_B(I-BR_B)^{-1}$。这些关系允许 $X$ 有零块。局部 $B$ 仅需逐胞元求 $d\times d$ 逆。

令 $D_B=AA^H-C_BC_B^H$。**欧氏严格收缩的充要条件是 $D_B\succ0$**。如果该条件成立，$AA^H\succ0$ 已推出 $A$ 可逆。只要 $A$ 可逆，精确范数为

$$
\|K_B\|_2^2=1-\lambda_{\min}(A^{-1}D_B A^{-H})
 =1-\lambda_{\min}(D_B,AA^H).
$$

因为 $I-K_BK_B^H=A^{-1}D_BA^{-H}$，且 $\lambda_{\max}(K_BK_B^H)=\|K_B\|_2^2$，应用可逆合同变换即证。正数 $d_* \le \lambda_{\min}(D_B)$ 时可用 $1-d_*/\|A\|_2^2$ 给 $\|K_B\|_2^2$ 一个上界。

**谱半径严格小于一**等价于矩阵铅笔 $\det(C_B-\lambda A)=0$ 的根全部在开单位圆内，也等价于存在 $W\succ0$ 使 $K_B^H W K_B\prec W$。铅笔等价性由 $C_B-\lambda A=A(K_B-\lambda I)$ 得到。若存在 $W$，代入任一特征向量 $u$，得 $(1-|\lambda|^2)u^H W u>0$。反之若 $\rho(K_B)<1$，对任意 $a\in(\rho(K_B),1)$，Jordan 幂每项可由 $c\,a^j$ 控制，因为尺度小于 $a$ 的指数乘以有限次多项式仍由 $c\,a^j$ 控制，零特征值的幂在有限步后消失。取 $W=\sum_{j\ge0}(K_B^H)^jK_B^j$，正定且绝对收敛，逐项相减得 $W-K_B^H W K_B=I$。特征值充要条件针对有限网格。计算单位圆内的谱并不控制非正规矩阵的有限步瞬态。

### 定理 3 · 精确的虚移位阈值与退极化极限

固定 $B_0=L_d+\beta_0 I$，也允许其含局部各向异性实部。令 $A_0=I+XB_0$、$C_0=X(G+B_0)$、$D_0=A_0A_0^H-C_0C_0^H$，并置

$$
\mathcal E=\operatorname{Im}_H X+X(\operatorname{Im}_H G)X^H,\qquad B=B_0+i\gamma I .
$$

则对任意实 $\gamma$，

$$
D_B=D_0-2\gamma\mathcal E.
$$

**证明。** $A=A_0+i\gamma X$ 且 $C_B=C_0+i\gamma X$。展开平方并相减，两个 $\gamma^2XX^H$ 消去，余项为 $i\gamma[X(A_0-C_0)^H-(A_0-C_0)X^H]$。代入 $A_0-C_0=I-XG$，方括号化为 $X-X^H+X(G-G^H)X^H=2i\mathcal E$。代回即证。

当 $\mathcal E\succeq0$ 时，固定 $B_0$ 后 $\gamma\ge0$ 无法把不满足的欧氏严格判据变成满足。取 $\gamma=-t$、$t\ge0$ 时，存在使 $\|K_B\|_2<1$ 的有限 $t$ **当且仅当** $D_0$ 在 $\ker\mathcal E$ 上正定。若 $\mathcal E\succ0$，精确不等式是

$$
2t>\lambda_{\max}(-\mathcal E^{-1/2}D_0\mathcal E^{-1/2}),\qquad t\ge0.
$$

对半正定情形，取正交分解 $\ker\mathcal E\oplus(\ker\mathcal E)^\perp$，依次记

$$
D_0=\begin{pmatrix}D_{00}&D_{01}\\D_{10}&D_{11}\end{pmatrix},\qquad
\mathcal E=\begin{pmatrix}0&0\\0&E_{11}\end{pmatrix}.
$$

当两块均非空时，需 $D_{00}\succ0$，且阈值计算用 $D_{11}-D_{10}D_{00}^{-1}D_{01}$ 和 $E_{11}\succ0$ 代替全矩阵。核为空使用上一式。正块为空时充要条件为 $D_0\succ0$。**证明。** 取 $v\in\ker\mathcal E$ 即得必要性。若 $D_{00}\succ0$，把二次型写成

$$
\big(x+D_{00}^{-1}D_{01}z\big)^H D_{00}\big(x+D_{00}^{-1}D_{01}z\big)
 + z^H\big(D_{11}-D_{10}D_{00}^{-1}D_{01}+2tE_{11}\big)z .
$$

第二项在 $E_{11}$ 能量坐标中转成实标量移位，得所述精确条件。若所有活跃材料块严格有损，其余块 $X=0$，且 $\operatorname{Im}_H G\succeq0$，则 $\mathcal E$ 在活跃空间严格正，在背景空间为零。对背景 $v$，$X^H v=0$ 从而 $A_0^H v=v,\ C_0^H v=0$，故 $v^H D_0 v=\|v\|_2^2$，核上判据自动通过。

**局部张量移位的精确设计条件。** 给定锚点 $X$ 和目标收缩因子 $0<q<1$，设 $B=B_0+\Delta B$、$U=X\Delta B$、$M_q=q^2A_0-C_0$、$D_{q,0}=q^2A_0A_0^H-C_0C_0^H$。设 $\Delta B$ 的许可空间为指定胞元块或对称张量块。则存在该结构的移位使 $\|K_B\|_2<q$，当且仅当存在该结构的 $\Delta B$ 使以下仿射矩阵不等式可行：

$$
\begin{pmatrix}
D_{q,0}+U M_q^H+M_q U^H & \sqrt{1-q^2}\,U\\
\sqrt{1-q^2}\,U^H & I
\end{pmatrix}\succ0.
$$

**证明。** $A=A_0+U,\ C_B=C_0+U$。展开 $q^2 AA^H-C_B C_B^H$ 得左上块减 $(1-q^2)UU^H$，恰是对右下 $I$ 的 Schur 补。配方即得正定性等价。Schur 补正定还迫使 $q^2 AA^H\succ0$，所以 $A$ 可逆。用定理 2 的合同变换即得到目标范数。$q=1$ 时，单独的左上块已给严格收缩的仿射可行性。给定块结构时可对目标 $q$ 二分，或按材料区域共享张量以缩减自由度。大网格优先标量谱界与 Krylov，本轮未给全尺寸 SDP 计时。

在一个公共模上，令 $x\ne0$、$h=x^{-1}$、$g$ 是 $G$ 的模态值、$b$ 是移位模态值，精确条件为

$$
|g+b|<|h+b|
\quad\Longleftrightarrow\quad |h|^2-|g|^2+2\operatorname{Re}\{\bar b(h-g)\}>0 .
$$

将两个模平方相减即证。$x>0,\operatorname{Re}g>h$ 时，任意 $b\ge0$ 使第一项和实移位贡献均严格为负。对 $b=c-it$，新增的余量是 $2t(\operatorname{Im}g-\operatorname{Im}h)$。例如 $x=1$、$g=2+0.1i$ 时，$b=-20i$ 给 $|g+b|^2=400.01$ 和 $|h+b|^2=401$，因此严格收缩。无耗暗模上若两虚部皆零，这个机制没有余量。若 $B=B_0-itI$ 且 $X$ 可逆，等式 $K_B=I-(I+XB)^{-1}(I-XG)$ 还表明 $t\to\infty$ 时 $K_B\to I$。取很大的移位可让证明更容易，却可让迭代变慢。

**静电推论。** 在全空间 Fourier 表示中，令 $P_\parallel(\xi)=\xi\xi^T/|\xi|^2$，$P_\perp=I-P_\parallel$。对 $\xi\ne0$，$G$ 的自由空间符号为

$$
\frac{k^2}{|\xi|^2-k^2-i0}P_\perp(\xi)-P_\parallel(\xi).
$$

分子为 $k^2 I-\xi\xi^T$，其纵向部分为 $-(|\xi|^2-k^2)$，故得上式。静电时，零延拓再限制至有界域使 $G_{\mathrm{es}}=-\mathscr R P_\parallel\mathscr R^H$。因 $0\preceq P_\parallel\preceq I$，$-I\preceq G_{\mathrm{es}}\preceq0$；精确保能量的 Galerkin 投影承袭该界。取总实移位 $B_0=\frac12 I$，则无耗 Hermitian $X$ 满足 $0\preceq X\preceq M I$ 时，

$$
\|K\|_2\le \frac{M}{1+M/2}\,\|G_{\mathrm{es}}+\tfrac12 I\|_2
\le\frac{M}{2+M}<1 .
$$

第一因子由 $x/(1+x/2)$ 在 $x\in[0,M]$ 单调递增得到，第二因子由谱区间得出。二维 $L_d$ 正好给此总移位，三维仅取 $L_d=\frac13 I$ 只给 $2M/(3+M)$ 的上界，可加 $\beta_0=1/6$。有限频率下，可把 $\|G-G_{\mathrm{es}}\|_2$ 加到第二因子的 $\frac12$ 上检查充足余量。去掉接触项后，纵向投影仍含于主值算子。

在有界域 $L^2$ 上，动态余核也有明确的有界性。三维 $\Phi_k-\Phi_0$ 的常数项后是 $O(|x|)$，其二阶导数及 $k^2\Phi_k$ 至多按 $|x|^{-1}$ 奇异。二维相应余项的二阶导数及 $k^2\Phi_k$ 至多按 $\log|x|$ 奇异。两者的平方在相应有界域可积，余核为 Hilbert–Schmidt，静电部分由 Fourier 投影控制。有限端口修正若由有界的有限秩算子给出，也保留有界性。于是连续形式的范数判据可用统一正间隙 $D_B\succeq\delta I$ 和有界可逆 $A$。仅逐向量严格正不足以推出统一收缩。譬如 $\ell^2$ 上的 $D_0=-I$ 和 $\mathcal E=\operatorname{diag}(1/j)$ 没有耗散核，但任意有限 $t$ 都留有负方向。连续谱和网格一致性需要单独的余量估计。

### 定理 4 · 观测决定的电流、暗空间判据与噪声

设 $S=U\Sigma V^H$。若使用接收白化 $W_r$，就在本定理用 $W_r S,W_rY$ 替代 $S,Y$。先用精确秩分解，令 $P=V V^H=S^\dagger S$，其中 $V$ 为非零奇异值对应的右基，$Q=I-P$。令 $V_a$ 列正交且 $V_a V_a^H=Q$。无噪时 $J_d=S^\dagger Y=PJ$，$J=J_d+V_a z$，且暗空间上

$$
z=f_a+K_a z,\qquad
f_a=V_a^H R_B\big[E^{\mathrm{obs}}+BJ_d\big],\qquad
E^{\mathrm{obs}}=F+GJ_d,\qquad
K_a=V_a^H K_B V_a .
$$

**证明。** 由 SVD 得 $S^\dagger S$ 是正交投影。将 $J=J_d+V_a z$ 代入 $J=R_B[F+(G+B)J]$，左乘 $V_a^H$，并用 $V_a^H J_d=0$，即得上述式子。还须满足亮空间兼容式

$$
P\big(J-R_B[F+(G+B)J]\big)=0.
$$

暗式是同一残差的 $Q$ 分量为零，二者相加才恢复原方程。即使未知材料给出接收数据一致的 $J_d$，暗式也未检验这项兼容条件。

若 $I-K_a$ 可逆，可把亮兼容写成精确的 Schur 残差。用 $V_d,V_a$ 给 $M=I-K_B$ 分块， $f=R_BF$ 的坐标为 $(f_d,f_a^{(0)})$，亮数据坐标为 $p=V_d^H J_d$。代入 $z=M_{aa}^{-1}(f_a^{(0)}-M_{ad}p)$，亮残差为

$$
(M_{dd}-M_{da}M_{aa}^{-1}M_{ad})p
- (f_d-M_{da}M_{aa}^{-1}f_a^{(0)}).
$$

这是用暗式替换亮残差中的 $z$ 得到的。若原 VIE 也可逆，Schur 矩阵可逆，因为它的任意核向量 $p$ 与 $z=-M_{aa}^{-1}M_{ad}p$ 会组成 $M$ 的核向量。此时该残差等于 Schur 矩阵乘亮电流与原物理解的亮电流之差，便于在保留数据的度量中用原方程复核。

**收缩与降幅。** $\rho(K_a)<1$ 是任意初值收敛到唯一暗解的充要条件。定理 2 的 Lyapunov 证明直接适用于 $K_a$，也有欧氏充要条件 $I-K_a^H K_a\succ0$。由逐步相减，误差 $e_j=K_a^j e_0$。固定 Neumann 截断在第 $j$ 步对本照明严格精确当且仅当 $K_a^j e_0=0$，对所有初误差严格精确当且仅当 $K_a^j=0$。Krylov 可用不同多项式求解 $I-K_a$，在可逆条件下也可精确终止。

因为 $V_a$ 是等距嵌入，$\|K_a\|_2\le \|K_B\|_2$。如果全空间 Lyapunov 权重 $W$ 与 $Q$ 对易，则 $P,Q$ 两空间在该权重下正交，$Q$ 在该范数下非扩张。因此对暗向量 $v$，$\|QK_B v\|_W\le \|K_B v\|_W\le q_W\|v\|_W$，其中 $q_W=\|W^{1/2}K_B W^{-1/2}\|_2<1$。若 $P$ 是 $K_B$ 的约化子空间，即 $PK_B=K_BP$，在亮暗基下 $K_B=\operatorname{diag}(K_d,K_a)$。这时谱半径的实际降幅为

$$
\rho(K_B)-\rho(K_a)=\max\{0,\rho(K_d)-\rho(K_a)\}.
$$

若进一步 $K_B$ 正规并且 $P$ 精确移除了按模排在最前的 $r$ 个正交特征向量，暗谱半径为 $|\lambda_{r+1}|$，降幅为 $|\lambda_1|-|\lambda_{r+1}|$。近似对齐时，对任意矩阵写 SVD $K_B=\sum_i \sigma_i u_i v_i^H$，逐项压缩并用三角不等式得

$$
\rho(K_a)\le\|K_a\|_2\le
\sigma_{r+1}+\sum_{i=1}^r\sigma_i\|Qu_i\|_2\|Qv_i\|_2 .
$$

这里尾项是原矩阵尾部 SVD 的范数上界，秩一项的范数是两向量范数的乘积。测量 $S$ 的大奇异向量本身不保证这些重叠小。后面的互易被动反例给出严格谱增。

**TSVD 及噪声。** 对固定阈值保留 $r$ 个正奇异值，定义 $L_s=V_r\Sigma_r^{-1}U_r^H$、$P=V_rV_r^H$。保留空间上的恒等式 $L_s S=P$ 仍成立；被丢弃的弱可见模式并入暗空间。对已知同一 $X$，若 $I-K_a$ 可逆，$\delta J_d=L_s\eta$，而 $\delta z=(I-K_a)^{-1}V_a^H K_B L_s\eta$。由于 $\delta J_d$ 与 $V_a\delta z$ 正交，

$$
\|\delta J\|_F
\le
\frac{\sqrt{1+\|(I-K_a)^{-1}V_a^H K_B P\|_2^2}}{\sigma_r(S)}
\|\eta\|_F .
$$

这里 $\eta$ 与 $S$ 用同一白化坐标。该式由两解相减并使用 $\|L_s\|_2=1/\sigma_r$ 得到。若只知 $\rho(K_a)<1$，仍须量化 $\|(I-K_a)^{-1}\|$。若用 Tikhonov 升维，$L_s S$ 的非零本征值变为 $\sigma_i^2/(\sigma_i^2+\lambda)$，不再幂等，这时用软数据残差描述。

### 定理 5 · 强散射锚点的逆级数与逐阶精确相消

固定移位 $B$。选定物理材料锚点 $X_*$、$R_*=R_B(X_*)$，并要求 $I-X_*G$ 可逆。令

$$
Z=(I-R_*T)^{-1},\qquad J_*=Z R_*F,\qquad \Psi_*=F+T J_* .
$$

给定线性局部材料映射 $\mathcal M\colon\mathbb C^p\to\mathbb C^{N\times N}$，其像为指定胞元张量块，写 $R(r)=R_*+\mathcal M(r)$。一般实参数材料约束可先在实坐标及其复化上做局部证明，再检查实数据的材料可行性。若用复坐标，回读 $X$ 后要检查被动性与互易等物理约束。令 $\mathcal W$ 是对整组向量化复数据的固定白化或加权。定义带权数据增量

$$
f(r)=\mathcal W\operatorname{vec}\{S[J(R_*+\mathcal M(r))-J_*]\}.
$$

令 $D_i=\mathcal M(u_i)$。第 $j$ 阶正向多线性算子为

$$
A_j(u_1,\ldots,u_j)=
\mathcal W\operatorname{vec}\{ S Z\,D_1(TZ)D_2\cdots(TZ)D_j\Psi_*\},\quad j\ge1 .
$$

当 $j=1$ 时中间无传播因子。**证明。** 两个重整化状态相减得到 $(I-R_*T)\delta J=\mathcal M(r)(\Psi_*+T\delta J)$。乘 $Z$ 后得到

$$
\delta J=(I-Z\mathcal M(r)T)^{-1}Z\mathcal M(r)\Psi_*.
$$

若 $\|\mathcal M(r)TZ\|_2<1$，可将 $Z$ 移到左边展开 Neumann 级数。具体地，$(I-Z\mathcal M T)Z=Z(I-\mathcal M TZ)$，且 $Z$ 可逆，有限和乘以 $I-\mathcal M TZ$ 等于 $I-(\mathcal M TZ)^{j+1}$，尾项趋零。这给出 $f(r)=\sum_{j\ge1}A_j(r,\ldots,r)$。锚点可以由原 VIE 的直接法或 Krylov 求出。证明只需 $Z$ 存在。

将 $A_1$ 写成白化材料 Jacobian 的 SVD。保留 $p_r>0$ 个奇异方向，材料图取 $\mathcal V=\operatorname{ran} V_r^{\rm mat}\subset\mathbb C^p$。数据图取 $\mathcal U=\operatorname{ran} U_r^{\rm mat}$，$\Pi$ 为到 $\mathcal U$ 的正交投影，$\mathcal L=(\Pi A_1|_{\mathcal V})^{-1}\Pi$。这个 $\Pi$ 作用于整组材料数据，和定理 4 中作用于电流的 $P$ 是不同的两个算子。令 $\delta y=\mathcal W\operatorname{vec}(Y-SJ_*)$、$w=\Pi\delta y$。以 $tw$ 为目标，定义 $r(t)=\sum_{k\ge1}t^k r_k$。有

$$
\begin{aligned}
r_1 &= \mathcal L w,\\
r_2 &= -\mathcal L A_2(r_1,r_1),\\
r_3 &= -\mathcal L\big[A_2(r_1,r_2)+A_2(r_2,r_1)+A_3(r_1,r_1,r_1)\big],\\
r_k &= -\mathcal L\sum_{j=2}^k\,
 \sum_{\substack{i_1+\cdots+i_j=k\\i_1,\ldots,i_j\ge1}}
 A_j(r_{i_1},\ldots,r_{i_j}),\qquad k\ge2.
\end{aligned}
$$

对应的 $R_k=\mathcal M(r_k)$，输出 $R_*+\sum_{k=1}^K R_k$。**证明。** 将多项式 $r_{\le K}(t)$ 代入每个 $A_j$。由多线性，$t^k$ 的系数是所有有序分拆 $i_1+\cdots+i_j=k$ 的和。在 $j\ge2$ 的各项中 $i_\ell\le k-1$，唯一含 $r_k$ 的项是 $A_1 r_k$。投影后由于 $\Pi A_1|_{\mathcal V}$ 可逆，逐阶唯一消去余项，且三阶两个 $A_2$ 交叉项都须保留。$r_{\le K}(t)=O(t)$，因此 $j>K$ 的和由前向几何级数界成 $O(|t|^{K+1})$；$j\le K$ 的有限多项式中未抵消项从 $K+1$ 次出现。于是

$$
\|\Pi f(r_{\le K}(t))-tw\|=O(|t|^{K+1}).
$$

等价地，对小 $w$ 直接代入 $t=1$，误差为 $O(\|w\|^{K+1})$，也为 $O(\|r\|^{K+1})$，因为在这一材料图的局部解上 $w$ 与 $r$ 的范数相当。后者可由 $\|\Pi f(r)-\Pi A_1r\|\le C\|r\|^2$ 及 $\sigma_{\min}(\Pi A_1|_{\mathcal V})>0$ 直接夹逼。

**全观测相消的准确条件。** 对一般目标曲线 $y(t)=\sum_{k\ge1}t^k y_k$，第 $k$ 阶要解 $A_1 r_k=y_k-v_k$，其中 $v_k$ 是上式双重求和。存在解当且仅当 $y_k-v_k\in\operatorname{ran}(A_1|_{\mathcal V})$，证明就是线性方程的值域定义。因此用 $\Pi$ 逆解逐阶保留的误差恰为 $(I-\Pi)(v_k-y_k)$。对于任意直数据射线，二阶散射离开该值域时，全观测二阶余项保留。若无噪观测确由同一图中的小材料扰动生成，定理 6 的局部唯一性保证投影逆分支回到这个材料。截断材料误差为 $O(\|w\|^{K+1})$，代入全观测解析正演，同样得到全观测与未参与拟合通道的截断误差阶。这个结论要求独立通道的正演也准确。

三阶相消消的是展开参数的三次系数。它含有锚点处所有阶数的传播，不能解释为对任何强对比样本直接从实测波形逐条删除三次散射路径。

### 定理 6 · 可计算收敛下界、半径比较与扰动界

取参数欧氏范数，$b_{\mathcal M}$ 满足 $\|\mathcal M(r)\|_2\le b_{\mathcal M}\|r\|$。令

$$
a=\|\mathcal W\operatorname{vec} S Z\|\,b_{\mathcal M}\|\Psi_*\|_F,\qquad
c=b_{\mathcal M}\|TZ\|_2,\qquad \mu=\|\mathcal L\| .
$$

上式的 $\|\mathcal W\operatorname{vec} S Z\|$ 表示 $U\mapsto\mathcal W\operatorname{vec}(SZU)$ 从 Frobenius 范数到白化数据范数的诱导范数。逐项取范数得到 $\|A_j(u_1,\dots,u_j)\|\le a c^{j-1}\prod_\ell\|u_\ell\|$。如果 $c=0$，图中的增量正演为线性。以下设 $c>0$、$\vartheta=\mu a>0$。定义

$$
z_*=(\sqrt{1+\vartheta}-\sqrt{\vartheta})^2,\qquad
r_{\mathrm{cert}}=\frac{z_*}{c\mu}.
$$

对 $\|w\|<r_{\mathrm{cert}}$，逆级数绝对收敛到局部唯一保留数据解。

**证明。** 令 $z=c\mu\|w\|$。对 $c\|r_k\|$，一次项由 $z$ 控制，$k$ 次项由递推中以非负模替换后的同系数控制。把这些非负系数的生成函数记为 $v$。由 \(\sum_{j\ge2}v^j=v^2/(1-v)\)，控制标量满足

$$
v=z+\vartheta\,\frac{v^2}{1-v},\qquad
v(z)=\frac{1+z-\sqrt{(1+z)^2-4(1+\vartheta)z}}{2(1+\vartheta)} .
$$

该分支在零点为零。其判别式的两个零点是 $z_*$ 及 $1/z_*$，所以泰勒级数在 $|z|<z_*$ 解析。代回方程按次递推，其所有系数非负。对实 $0\le z<z_*$，有 $0\le v(z)<1-\sqrt{\vartheta/(1+\vartheta)}<1$；这是由 $z=v-\vartheta v^2/(1-v)$ 在该区间严格增至临界值 $z_*$ 得到。故原级数满足 $c\sum_k\|r_k\|\le v(z)<1$，正向展开也绝对收敛，可交换求和顺序，逐阶恒等式成为实际的 $\Pi f(r)=w$。

在 $\|r\|,\|\tilde r\|\le u$ 且 $cu<1$ 的球内，$A_j(r,\ldots,r)-A_j(\tilde r,\ldots,\tilde r)$ 可用逐个替换参数的 $j$ 项表示，范数不超过 $j a c^{j-1}u^{j-1}\|r-\tilde r\|$。因此 $r\mapsto\mathcal L w-\mathcal L\sum_{j\ge2}A_j(r,\ldots,r)$ 的 Lipschitz 常数不超过

$$
\kappa(u)=\vartheta\,[(1-cu)^{-2}-1].
$$

当 $cu<1-\sqrt{\vartheta/(1+\vartheta)}$ 时 $\kappa(u)<1$。在该球中任意两解相减即可得局部唯一性。两份白化数据在同一球内分别有解时，移项得

$$
\|\tilde r-r\|\le\frac{\mu\|\Pi(\tilde y-y)\|}{1-\kappa(u)}.
$$

有严格余量时可选包含两解的稍大球。材料回读的微分是 $dX=(I-RB)^{-1}(dR)(I-BR)^{-1}$。由 $X=(I-RB)^{-1}R$ 求导得 $(I-RB)dX=dR(I+BX)$，再用 $I+BX=(I-BR)^{-1}$ 即证。因此 $\|I-RB\|$ 的大小本身不足以控制材料噪声，应检查相应最小奇异值。系数二阶的直接噪声界已经包含额外逆敏感度。若 $\|r_1\|\le s$ 且投影数据扰动不超过 $\varepsilon$，则

$$
\|\delta r_2\|\le \mu a c (2s+\mu\varepsilon)\mu\varepsilon .
$$

这是把 $A_2(r_1+\delta r_1,r_1+\delta r_1)-A_2(r_1,r_1)$ 展为两交叉项和一自项，并用 $\|\delta r_1\|\le\mu\varepsilon$ 得到。

**与 IBS 的半径比较。** 在完全相同的数据图与权重下，把 $B=0$ 作为同锚点对照，则两张材料图各自上述证书的比值为

$$
\frac{r_{\mathrm{cert}}(B)}{r_{\mathrm{cert}}(0)}
=\frac{c_0\mu_0}{c_B\mu_B}
\frac{(\sqrt{1+\vartheta_B}-\sqrt{\vartheta_B})^2}
 {(\sqrt{1+\vartheta_0}-\sqrt{\vartheta_0})^2}.
$$

这是下界之间的比值，需分别量化参数图与算子。在零锚点、相同材料线性模板且采用相同 $a,\mu$ 界时，该证书比为 $\|G\|_2/\|G+B\|_2$，可大可小。原频正演欧氏收缩并不蕴涵逆证书变大。

真实半径可在单模精确比较。设 $S=F=1$，$y=x/(1-gx)=r/[1-(g+b)r]$，则

$$
x(y)=\frac{y}{1+gy},\qquad r(y)=\frac{y}{1+(g+b)y}.
$$

直接求解两个一次分式即得。以 $y=0$ 为中心，若分母斜率非零，唯一极点离原点的距离分别为 $1/|g|$ 和 $1/|g+b|$。因此重整化坐标的真实半径倍率为 $|g|/|g+b|$。若 $b=-g\ne0$，$r(y)=y$ 整解析，回读 $x=r/(1-br)$ 恢复原极点。在多维中，若固定同一数据投影、同一物理可行材料流形和同一局部逆分支，两种解析坐标的最终 $X(w)$ 在原点邻域逐点相同。逐阶求导得其泰勒系数相同，从而相同数据方向上的物理泰勒半径完全相同。改变留存观测、材料先验或扩展中心会改变被比较的问题。$R$ 的级数加有理回读有时能越过 $X$ 多项式的收敛区，但仍须绕开真实奇点，并核对回读是否稳定。

物理回读可以单独认证。记 $M_*=I-R_*B$，若 $\|M_*^{-1}\mathcal M(r)B\|_2<1$，则 $I-R(r)B=M_*[I-M_*^{-1}\mathcal M(r)B]$ 可逆，逆的范数由几何级数控制。被动性、互易性及材料盒仍须对 $X(r)$ 直接检查。定理中的数据半径首先是 $R$ 图的解析证书。

### 定理 7 · 隐式相消与有噪观测的稳定化

冻结白化、材料右奇异子空间及数据左奇异子空间。在 $\alpha=0$ 且定理 6 的局部条件满足时，求解 $\Pi f(r)=w$ 自动包含定理 5 的全部相消系数。因为它与级数解满足同一方程，在相应球中解唯一。实际求解可用精确场残差和阻尼 Gauss–Newton，每次在 $\mathcal V$ 上解增量，并以物理回读和原 VIE 核验。

有噪时可求

$$
\min_{r\in\mathcal V,\ X(r)\in\mathcal C}
\tfrac12\|\Pi[f(r)-\delta y]\|^2+\tfrac{\alpha}{2}\|r\|^2 ,
$$

其中 $\mathcal C$ 是允许的原材料集合。初始 $\Pi$ 由 $\sigma_{\rm cut}$ 冻结，$\alpha$ 与停止由白化噪声预算或已划定的验证集决定。受限步长和误差预算避免把残差逼到噪声以下。以 $\alpha>0$ 求出的响应含偏差，需分别记录保留投影和原观测残差。在线性锚点，不等式约束未激活时，正则化更新在每个奇异方向乘 $\sigma_i/(\sigma_i^2+\alpha)$，这是标量目标 $\frac12|\sigma_i r_i-y_i|^2+\frac\alpha2|r_i|^2$ 的驻点。由 $(\sigma_i-\sqrt{\alpha})^2\ge0$，最大放大不超过 $1/(2\sqrt\alpha)$。定理 6 给出了无活动约束且固定图时的非线性局部扰动界。远离锚点应复核局部灵敏度、接受步和原数据失配。

若要让实际测量进入电流求解，可用定理 4 的 $J_d$ 初始化原 VIE Krylov，或在噪声大时解

$$
\widehat J=\arg\min_J
\|\mathsf A_X J-XF\|_F^2+\lambda\|W_r(SJ-Y)\|_F^2,\qquad \mathsf A_X=I-XG,\ \lambda>0 .
$$

记 $M_\lambda=[\mathsf A_X;\sqrt\lambda\,W_r S]$。其零空间恰是两个块的零空间的交，因为 $\|M_\lambda v\|_2^2$ 是两个非负平方之和。若交空间为零，则 $M_\lambda$ 满列秩并给出唯一解。对观测扰动，$\delta\widehat J=M_\lambda^\dagger[0;\sqrt\lambda W_r\eta]$，因此噪声放大至多 $\sqrt\lambda/\sigma_{\min}(M_\lambda)$。这个界直接来自最小二乘 SVD，独立于暗迭代的谱半径。软约束电流只用来生成候选或初始化。最终端口由候选材料的原方程正演计算。

隐式求解只需状态、切线和伴随。对 $J=X(F+GJ)$ 求微分并移项得

$$
dJ=(I-XG)^{-1}(dX)(F+GJ),\qquad df=\mathcal W\operatorname{vec}(S\,dJ).
$$

对任意数据对偶 $q$，把 $\mathcal W^Hq$ 整形成 $m\times n_s$ 数组 $Q_y$，求 $(I-XG)^H\Lambda=S^H Q_y$。则 $\operatorname{Re}\langle q,df\rangle=\operatorname{Re}\operatorname{tr}[\Lambda^H(dX)(F+GJ)]$。这由代入 $df$、移出 $S^H$ 再用伴随方程得到。材料图的链式导数采用定理 6 的 $dX$。每一步都用同一 $G$ 及 $G^H$，因而可复用固定 FFT 核。

## 2. 反例与失效边界

**一个复标量仍可能无解。** 固定 $X=I$，取两个无耗模 $g_1=0,g_2=3$。定理 3 的单模不等式分别给 $1+2\operatorname{Re}b>0$ 和 $-8-4\operatorname{Re}b>0$，即 $\operatorname{Re}b>-1/2$ 和 $\operatorname{Re}b<-2$，矛盾。原正演仍可逆。可直和一个被接收的有辐射损耗亮模，令两模处于完全暗空间，保留 $\operatorname{Im}_H G\succeq0$。这是互易被动矩阵模型，说明仅有被动性无法推出公共复标量严格收缩。每模取 $b_j=-g_j$ 可代数消去传播，但实际 Maxwell 光谱基通常不局部。取 $B=-G$ 同样令 $K_B=0$，其 $R_B$ 已包含原正演逆。

**暗压缩可把收敛变成发散。** 取 $X=I,\ B=0,\ S=(0.05,0)$，$a=0.8,\ h=0.81$，令

$$
G=\begin{pmatrix}a+ih&ia\\ ia&-a+ih\end{pmatrix}.
$$

$G^T=G$，$\operatorname{Im}_H G=\left[\begin{smallmatrix}h&a\\a&h\end{smallmatrix}\right]\succ0$ 的本征值为 $h\pm a$，最小值 $0.01>\|S\|_2^2$ 还给出 $\operatorname{Im}_H G\succeq S^H S$。直接平方得 $(G-ihI)^2=0$，故 $\rho(K_B)=h=0.81$。暗空间由第二坐标张成，$\rho(K_a)=|-a+ih|=\sqrt{1.2961}\approx1.1385$。该反例可嵌入更多分量，满足离散互易与耗散不等式。未将它认定为某一特定连续场或端口几何的实现。

**全波形逐阶相消可能没有解。** 令 $S=I_2$、$F=e_1$、$R(r)=rI_2$、$T=\left[\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right]$。由 $(I-rT)(I+rT)=(1-r^2)I$，

$$
f(r)=\big(r/(1-r^2),\ r^2/(1-r^2)\big)^T .
$$

给数据射线 $(t,0)^T$，第一阶方向是 $e_1$。二次贡献在 $e_2$，任意 $r_2$ 经 $A_1$ 只能改 $e_1$，所以全残差从二阶起。固定 $\Pi=e_1e_1^H$ 则可以任意阶匹配第一通道。若第二个材料自由度同时被所有可用激励和接收屏蔽，增加相消阶数也无法建立材料辨识性。

**强谐振、极端对比和低信噪比。** $\sigma_{\min}(I-X_*G)$ 很小时，$Z$ 与畸变接收可严重放大状态误差，相消局部半径可很小。高对比使 $R$ 逼近回读极点，较小的 $R$ 误差也能变成很大的 $X$ 误差。无噪投影和噪声下的真实端口预测应分别报告。若两个合法材料在白化端口的距离 $\le 2\varepsilon$，取两观测的中点即可各用至多 $\varepsilon$ 的噪声解释；由三角不等式，任何单个重建至少对其中一个材料产生其材料距离一半的误差。未退去的探头耦合、端口加载漂移及跨网模型误差也占用同一观测误差预算。Padé 可作为候选加速，分母小或原端口预测劣化时弃用。它没有统一的谱或逆半径保证。

## 3. 极简算法与复现

输入为同一背景的 $G,F,S$、白化数据、物理可行材料锚点和少量允许的材料方向。误差预算控制状态求解容差、SVD 保留及外层停止。有限端口加载中，$Gv$ 可由填零 dyadic FFT 加已校准的低秩端口乘积组成，伴随共轭转置所有因子。胞元退极化与动态自项都按原离散记账。

```text
build fixed dyadic apply G and adjoint GH, using the original self term
choose physical X_anchor
B0 = cell depolarization Ld
choose B = B0 - i*t*I using the anchor norm test when available
freeze B in the chart
solve the original VIE at X_anchor for J_anchor
R_anchor = per-cell solve(I + X_anchor B, X_anchor)
T = G + B
use Krylov with fixed G for Z(v) = solve(I - R_anchor T, v)
form or apply the whitened A1 and keep its reliable singular directions
w = projected whitened measurement difference

predict r1 = Lmat(w)
evaluate A2, A3 from the ordered T and Z applications
predict r2 and r3 by the stated recursion if the chart residual can resolve them
for each candidate degree accepted for audit:
    read out X = R(I - BR)^(-1) by local solves and check physical constraints
    solve (I - XG)J = XF and compute original training data residual
    keep improvements on the original training residual and stop at the noise budget
if the retained residual requires refinement:
    solve the constrained projected residual with damping and exact Jacobian actions
    accept a step only after original VIE and original training data checks
return material and all reported predictions from the original physical VIE
```

接收 TSVD 只需一次计算，可用 $J_d$ 作 Krylov 初值。若使用暗固定点，先检验 $K_a$，再核验亮兼容残差。欧氏收缩证书来自确定的界或精确小矩阵，单次幂迭代和 Ritz 估计需要保留其经验性质。不能取得收缩证书时可以直接使用原 VIE Krylov。高阶显式计算建议止于能通过原端口审核的阶数，图外分量的残差单独保留。实际材料全场优化可让 $\Pi$ 作子问题的预条件表示，把完整白化 $Y$ 留在外层原频目标中。把锚点移动到已审核材料时重新线性化，定理的误差阶数对每个固定锚点单独成立。

### 矢量合成见证

两件独立的合成结构各采用三个已知区域的复各向同性对比，边长均为 $0.6\lambda$。二维 TE 用 $4^2$ 网格和源盘元积分，三维用 $3^3$ 网格和源球元积分，后者复用了 SRAP 半球阵布局与 Green 点核。两者各五个照明、八个拟合接收与四个留出接收。原式独立重解给数据与候选评分，沿同一物理材料路径配对固定秩 2 和秩 3。两组分别是 $N=32$ 和 $N=81$。该设计用于验证阶数、能量判据与材料偏差，两个样本、同网格、已知区域均限制解释范围。

| 同锚点、同内部算子 | 2D TE | 3D 矢量 |
|---|---:|---:|
| 原 Born $\rho(X_*G)$ | 3.86718 | 2.98883 |
| 仅加 $L_d$ 时 $\rho(K)$ | 1.51425 | 1.63232 |
| 虚移位阈值 $t_{\mathrm{crit}}$／实际 $t$ | 2.06410／2.58112 | 1.12078／1.40197 |
| 复移位后 $\lambda_{\min}(D_B)$／$\|K\|_2$ | 0.51611／0.99747 | 0.37996／0.99322 |
| 复移位后 $\rho(K)$ → $\rho(K_a)$ | 0.97289 → 0.97426 | 0.95779 → 0.95657 |
| 秩 2 投影残差一次、二次、三次截断的斜率 | 2.049，3.057，4.056 | 2.037，2.987，4.012 |
| 秩 2 三次截断的留出残差斜率 | 1.038 | 0.999 |
| 秩 2 三次截断的相对留出／材料增量误差 | 11.52%／33.67% | 10.63%／28.39% |
| 秩 3 三次截断的相对留出／材料增量误差 | 0.000301%／0.000208% | 0.0000812%／0.0000731% |
| 同锚点秩 3 的数据半径下界 $B=0$ → $B=L_d-itI$ | $2.9981\times10^{-4}$ → $1.2983\times10^{-3}$ | $1.6119\times10^{-4}$ → $6.2727\times10^{-4}$ |

斜率用四个物理幅值 $0.005,0.0025,0.00125,0.000625$ 的绝对误差做对数拟合。百分比取最小幅值，分母分别为真实留出数据增量和真实胞元材料增量。两者都用原 VIE 回放。秩 3 保留完整的三个材料方向，留出斜率分别为 $(2.068,3.045,4.028)$ 和 $(2.033,2.985,4.003)$。秩 2 的材料偏差低幅值极限由丢失的材料切向决定。两维同数据图的定理 6 下界分别扩大 **4.33 倍**和 **3.89 倍**，投影矩阵的 Frobenius 差均小于 $5\times10^{-15}$。两侧使用各自的三参数欧氏范数与同一原端口单位，结论针对下界。复移位缺陷恒等式的相对误差分别为 $1.07\times10^{-15}$ 和 $7.35\times10^{-16}$。

最弱材料数据方向在线性提升中的单位噪声增益为 0.1293／0.4415，对应该算例原数据单位。采用秩 2 后该方向被压到舍入误差，但其真实材料分量也丢失。两组 Jacobian 条件数为 12.64／8.41。噪声见证测量的是线性提升及截断偏差。隐式带噪优化、实测 Port–Maxwell 校准和跨网格矢量重建尚未计分。首轮较大幅路径离开被动材料域，完整记录随结果保留；主扫描统一缩小四倍，所有主扫描真值与候选均通过 $\operatorname{Im}\chi>0$。

主扫描每维有 29 次原式正演共 145 个源列，另有锚点和半径对照的密集块求解。全脚本在单线程 Apple M4 上约 1.16 CPU 秒、1.64 墙钟秒，计几何装配、主／失败两批计算和图及 NPZ 写出。它给出机制见证和实测费用的边界，没有 FFT／Krylov 加速排名。

![矢量算例的投影残差阶数和留出接收误差](witness_mechanism.png)

运行入口、材料图及数组读取见[交接](handoff.html)。旧观测索引、材料先验和配对合同见[实验约定](PROTOCOL_ZH.md)。[脚本](witness.py) · [完整结果](witness_results.json) · [原始数组](witness_arrays.npz)

## 4. 里程碑文献的差异

| 方法 | 原工作的核心 | 与本研究的关系 |
|---|---|---|
| Chen 的 SOM／Zhong–Chen TSOM | 从观测谱取确定电流，对弱电流分量优化。TSOM 先在低维子空间获得初解，再升维。 | 明暗电流分解属同一脉络。这里额外给出压缩动力学的充要判据、谱增反例，以及按畸变材料 Jacobian 冻结的另一重观测投影。[SOM](https://doi.org/10.1109/TGRS.2009.2025122) · [TSOM](https://doi.org/10.1088/0266-5611/25/8/085003) |
| NIE／CIE-I | 调整对比变量并重写状态方程。NIE 允许复 $\beta$，已有负虚部的建议。3D CIE-I 在矢量积分方程上用确定／模糊对比源及 Fourier 子空间反演。 | 局部移位由既有换元出发。这里针对整个电流传播算子给出非交换乘序、欧氏充要条件、耗散核阈值和局部张量移位的可行性判据。[NIE](https://doi.org/10.1109/TAP.2016.2535492) · [3D CIE-I](https://doi.org/10.3390/jimaging5020027) |
| Hursán–Zhdanov 三维 contraction IE | 在层状导电背景重写前向积分方程，构造能量收缩并对照迭代解法。 | 已有三维前向收缩先例。本研究固定 $G$ 并分析 $R_B(G+B)$ 的局部加性分裂和端口可辨识逆级数。[Hursán–Zhdanov，2002](https://doi.org/10.1029/2001RS002513) |
| Osnabrugge 等／Vettenburg 等 Convergent Born | 复参考背景改变 Green 预解式并配合材料相关修正，求已知介质的正演。Vettenburg 等扩展到 Maxwell 张量，证明条件受耗散结构影响。 | 本研究保留同一出射或加载 $G$，以局部恒等分裂取消自项并证迭代收缩。反演半径需要另算。[标量正演](https://arxiv.org/abs/1601.05997) · [矢量正演](https://doi.org/10.1364/OE.27.011946) |
| Moskow–Schotland IBS | 用一阶正则逆递推数据幂次；分析扩散波的收敛、稳定和近似误差，并讨论标量传播波。Hoskins–Schotland 给出较弱条件的几何函数论分析。 | 二、三阶公式属于 IBS 的级数反演。这里固定强材料锚点和可辨识图，给出保留数据精确相消、图外逐阶兼容式及回读半径的区别。[Moskow–Schotland，2008](https://arxiv.org/abs/0804.2681) · [Hoskins–Schotland，2022](https://doi.org/10.1088/1361-6420/ac661f) |
| Weglein 等 ISS | 地震反射中以逆散射子级数衰减指定的表面和内部多次波，可在该任务中跳过地下材料重建。 | 同样按散射阶数组织，但这里重构局部介电材料，并用端口 Taylor 系数定义相消。[Weglein 等，1997](https://doi.org/10.1190/1.1444298) |
| Chew–Wang DBIM | 更新当前介质的场与传播响应，用畸变 Born 一阶子问题更新材料。 | 精确锚点导数与 DBIM 共用畸变线性化。这里同锚点计算显式二、三阶项与局部可辨识证书。移动锚点并用一阶阻尼时回到同类迭代。[Chew–Wang，1990](https://doi.org/10.1109/42.56334) |

最值得同预算验证的是同一物理锚点上的 **B=0 IBS、局部移位 IBS 和精确状态 DBIM**，共享材料图、噪声、发收留出及原频重解计费。上表是机理对照。检索核对于 2026-12-06，覆盖所列原论文、作者文本及术语定义，Semantic Scholar 部分检索触发限流后用原论文核对关键主张。是否构成文献上的优先贡献仍需更广的近邻检索。
