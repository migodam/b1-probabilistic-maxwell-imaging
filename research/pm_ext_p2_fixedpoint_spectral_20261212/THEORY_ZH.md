# 端口谱整形的可达界、暗模与反射迭代

[总报告](REPORT_ZH.md) · [冻结设计](DESIGN_ZH.md) · [复算入口](HANDOFF_ZH.md)

本文讨论有限维、已按体积求积平衡的离散方程。对无界算子，点谱之外还可能有连续谱，以下有限维收敛证明不能直接照搬。约定 $e^{-i\omega t}$、$J=XE$、$\operatorname{Im} A=(A-A^*)/(2i)$。$T$ 表普通转置，星号为 Hermitian 伴随。互易用前者，能量和奇异值用后者。将式中频率固定，除非明确讨论解析延拓的极点。

## 1　先还原物理观测

母论文 port_maxwell_report_v8.pdf 第 4.1 节（第 11 页，式 (11)–(15)） 给出 $E=Bi+GJ,\ v=Zi+CJ,\ C=\kappa B^T$，其中 $B=B_{\rm em},\,G=G_{\rm oc},\,Z=Z_{\rm oc}$，$\kappa=+i\omega\epsilon_0$。原求积与端口归一必须随算子一起使用。若注入为 Norton 源 $i_s$，$i=i_s-Yv$，消元得

$$
U=(I+YZ)^{-1}Y,\qquad G_v=G-BUC,\qquad e_v=B(I+YZ)^{-1}i_s.
$$

**命题 1（从参考坐标返回任意码）。** 为复用全部列，先取 $i_s=I+YZ$，这样 $e_v=B$。令 $J_0=(I-XG)^{-1}XB,\ D=CJ_0$，并在相同右端 $B$ 上用 $G_v$ 解 $J_v$，写 $D_v=CJ_v$。则

$$
T=(I+UD)^{-1},\quad J_v=J_0 T,\quad D_v=DT,\quad
T=I-UD_v,\quad J_0=J_v(I-UD_v)^{-1}.
$$

证明。展开 $(I-XG_v)J_0=XB(I+UD)$，右乘 $T$。由 $UDT=I-T$ 得逆变换。再令 $Z_t=Z+D_vT^{-1}$，物理码 $k$ 的电流和电压就是 $(I+Y_kZ_t)^{-1}i_s^{(k)}$ 和 $Z_t i^{(k)}$。$E_v=E_0T$ 同理。不同源驱动的虚拟模 $F$ 可另解 $J_v(F)$，有

$$
J_0(F)=J_v(F)+J_v(B)(I-U C J_v(B))^{-1}U C J_v(F).
$$

直接代入即可。以上假设所有用作枢轴的矩阵可逆。特别地，矩阵行列式引理给出

$$
\frac{\det(I-XG_v)}{\det(I-XG)}
 =\det(I+UD)=\frac{\det(I+Y Z_t)}{\det(I+YZ)}.
$$

一个参考失效时，可尝试其他参考。若原开路就在真极点，不能以不存在的开路逆为证明起点。负载可能使某一物理驱动方程可解，此时应保留耦合方程。解的代数等价并不推出舍入误差相同。设 $\widehat J_v=J_v+F$，$\widehat T=T-UCF$。直接相减得到

$$
\widehat J_0-J_0=(I+J_0UC)F\widehat T^{-1}.
$$

右侧明确给出了还原误差放大。试验必须以还原后的物理残差和原码重投影作检查。互易微分 $dZ_t=\kappa E_0^T(dX)E_0$ 随之保持。相同损失、正则、初值、精确切线和相同 LM 决策下，精确换参考不会改变材料迭代序列。有限内迭代、代价、辅助变量、正则权重以及截断改变时才可能出现差别。

合成母程序用未平衡的偶极张量和归一化反应端口，代码中 $C=-i c h^3 B_{\rm code}^T$，$c>0$。这是同一双线性配对的不同标度。若取归一化 $\kappa=i$，体积坐标同时变为 $E'=i\sqrt{c h^3}E,\ J'=i\sqrt{c h^3}J$，则 $B'=i\sqrt{c h^3}B_{\rm code}$、$C'=i(B')^T$，且 $B'UC'=B_{\rm code}UC_{\rm code}$。不能仅翻转代码中 $\kappa$ 的符号。

## 2　Port-Feedback Spectral Shaping 定理

### 2.1　一般离散互易系统的硬界

设 $m$ 个端口，$P$ 是到 $\ker C$ 的正交投影，$Q_B$ 是到 $\ker B^*$ 的正交投影。对所有适定负载都有

$$
\max\{\|GP\|_2,\ \|Q_BG\|_2,\ \sigma_{m+1}(G)\}
\ \le\ \|G_v\|_2\ \le\ \|G\|_2+\|B\|_2\|U\|_2\|C\|_2 .
$$

前两项来自 $G_vP=GP,\ Q_BG_v=Q_BG$。秩不超过 $m$ 的更新在前 $m+1$ 个右奇异向量张成的空间内必有非零核向量，在此方向上原算子的增益至少为 $\sigma_{m+1}$。右界用三角不等式。对 $T_\beta=R_\beta(G_v+\beta I)$ 可把 $G,B$ 分别换为 $R_\beta(G+\beta I),R_\beta B$。奇异值的下界本身不能当作谱半径的下界。

更精细的谱判别只需一个端口尺寸的行列式。记 $T_0=R_\beta(G+\beta I)$，在 $\lambda\notin\sigma(T_0)$ 上有

$$
\det(\lambda I-T_\beta)=\det(\lambda I-T_0)
\det[I+U C(\lambda I-T_0)^{-1}R_\beta B].
$$

这是行列式引理，延拓时须计入极点与零点的抵消。若 $T_0v=\lambda v,\ Cv=0$，则 $T_\beta v=\lambda v$ 对每个 $U$ 精确成立，故 $\rho(T_\beta)\ge|\lambda|$。这适用于电流坐标。在场坐标 $GX$ 上相应条件是 $CXv=0$。受保护的是该谱值，整个矩阵的最大模还要比较其余谱值。对于近暗单位向量，$\|(T_\beta-\lambda I)v\|\le\|R_\beta BU\|\|Cv\|$，这是伪谱估计。若 $T_\beta=V\Lambda V^{-1}$，左乘 $V^{-1}$ 可得至谱距离不超过 $\operatorname{cond}_2(V)$ 倍该残差。缺少条件数时不能删掉这项。

**反例。** $G=\operatorname{diag}(0.4i,5i)$，只在第一坐标增加耗散，$G_v=(G^{-1}-iy e_1e_1^T)^{-1}$。$e_2$ 从未被端口直接看见。$X=I$ 时谱半径始终为 5。把材料换成正定的 $X_{11}=X_{22}=1,\ X_{12}=X_{21}=0.5$ 后，$XGe_2$ 有模长 2.5 的亮分量。$y=0,1,4$ 时 $\rho(XG_v)$ 分别为 5.10624、5.07458、5.03936。用实正交变换对角化 $X$ 也得到对角材料的反例。[直接复算](results/dark_rotation.csv)

### 2.2　可以定位极点的耗散模型

固定频点的 $G-BUC$ 恒等式没有指定频率依赖。为能谈极点，附加以下互易窄带实现。令 $H=H^T$、$D=D^T\succeq0$ 及 $W$ 为实矩阵，$s>0,r\ge0$，$A=H-zI-iD$，取归一化 $\kappa=i$，

$$
G=sA^{-1},\quad B=i\sqrt{s}\,A^{-1}W,\quad C=iB^T,\quad
Z=rI-iW^TA^{-1}W .
$$

对实频 $z$，$\operatorname{Im} A^{-1}=A^{-*}D A^{-1}\succeq0$，故 $\operatorname{Herm} Z\succeq0$。对常数实对称电导 $Y\succeq0$，记 $L=(I+rY)^{-1}Y\succeq0$。Woodbury 公式直接给出

$$
G_v=s[H-zI-iD_Y]^{-1},\qquad D_Y=D+WLW^T .
$$

先对正定 $Y$ 展开，再连续延拓到零电导。加载后的极点为 $H-iD_Y$ 的特征值。若极点 $p$ 有归一化右模 $u$，则

$$
-\operatorname{Im}p=u^*Du+\|L^{1/2}W^Tu\|^2,\qquad
\|G_v(\omega)\|_2=\frac{s}{\sigma_{\min}(H-\omega I-iD_Y)}
\le\frac{s}{\lambda_{\min}(D_Y)} .
$$

最后一个上界要求分母为正，由单位向量二次型的虚部得到。$D=dI$ 且 $Y$ 对该模耦合方向严格耗散时，极点半宽严格大于 $d$。无损时任一保留的实极点都对应 $H$ 的本征模且满足 $L^{1/2}W^T u=0$。只有 $L$ 在 $W^T$ 的值域上正定时，才可进一步断定 $W^T u=0$，否则未加载的端口也可能携带该模。$W^Tu=0$ 的原本征模则保留原极点。对于有简并的原极点，须在其整个本征子空间内检查耦合秩。$D$ 非标量时上式比较的是同一个加载后的向量，不能用它给开路与加载的各条谱支逐一排序。含频散的终端须把额外状态一起实现，固定频率的被动性不足以支持上述窄带极点公式。

**可交换的精确增益。** 若三块 $H,D,WLW^T$ 共同正交对角化，记对应对角元为 $h_j,d_j,\ell_j$，则
$$
g_j(y)=\frac{s}{h_j-\omega-i(d_j+\ell_j)},\qquad
\frac{|g_j(0)|}{|g_j(y)|}
=\sqrt{\frac{(h_j-\omega)^2+(d_j+\ell_j)^2}{(h_j-\omega)^2+d_j^2}} .
$$
范数等于各 $|g_j|$ 的最大值。若 $X$ 也在此基上对角化，Born 与 CIE 的半径分别为 $\max_j|\chi_j g_j|$ 和 $\max_j|\chi_j(g_j+\beta)/(1+\beta\chi_j)|$。额外的模态叠加可能把起决定作用的模切换到另一个通道。

单一亮共振 $\omega=h_1=1,\ d=1/(2Q),\ \ell=w^2y/(1+ry)$，令 $X=\chi I,\ \chi>0,\ \beta\ge0$。其 CIE 模收缩当且仅当

$$
d+\frac{w^2y}{1+ry}>\frac{s}{\sqrt{\chi^{-2}+2\beta/\chi}}\equiv d_*.
$$

Born 取 $\beta=0$。令 $\delta=d_*-d$。若 $\delta<0$，开路已经通过。若 $\delta\ge0$，须有 $w^2>r\delta$ 且 $y>\delta/(w^2-r\delta)$，还要满足可实现上限。等号是单位圆。其他模均不支配时，电导越大该半径越小。该例有可证明的区间最优 $y^*=4$，并无要求所有物体都取这个值。

### 2.3　两模相互耦合时，范数最优与谱半径最优分离

取 $H-\omega I=\left[\begin{smallmatrix}0&a\\a&0\end{smallmatrix}\right]$，$D=dI$，$W=e_1$，$\ell=y/(1+ry)$。两个极点为

$$
p_\pm=\omega-i(d+\ell/2)\ \pm\sqrt{a^2-\ell^2/4}.
$$

两支在 $\ell=2a$ 合并。其后其中一支回到靠近实轴的位置。直接求 $A_Y^*A_Y$ 的两个根可得

$$
\|G_v\|_2=s/(\sqrt{a^2+(d+\ell/2)^2}-\ell/2).
$$

当 $a>0$ 时分母严格递减，范数最小点为开路。令 $b=\sqrt{a^2-\ell^2/4}$，$\Delta=a^2+d^2+d\ell$。对 $\beta\ge0$，

$$
\rho(G_v+\beta I)^2=
\begin{cases}
\beta^2+(s^2+2\beta s b)/\Delta,&0\le\ell\le 2a,\\
\beta^2+s^2/(d+\ell/2-\sqrt{\ell^2/4-a^2})^2,&\ell>2a.
\end{cases}
$$

第一段分子递减、分母递增，第二段中的有效半宽递减。因此在可实现区间内，均匀正对比下该两模 CIE 的最优 $\ell$ 是 $2a$ 截到可达区间。$d>0$ 时 Born 也在此取最小值。结论来自显式谱式，在合并点无需假设可对角化。另两条非共振谱支在本试验参数下均更小。

本轮取 $a=0.2,\ r=0.25,\ s=0.05$，最优电导 $4/9$。$Q=500,\chi=10,\beta=0.6$ 时，$\rho$ 由 1.21428 降为 0.92789，同时 $\|G_v\|_2$ 从 0.25000 **升至** 0.59844。最优点 $\|T_\beta\|_2=1.34658$，$\|T_\beta^{13}\|_2=3.78265$，第 320 步才首次小于 $10^{-8}$。$y=4$ 则 $\rho=3.47596$。这也是反驳过强加载和只看一步范数的被动例子。[闭式、全谱与瞬态对照](results/mixed_exact.csv)

## 3　PS-CIE 的等价式与精确门槛

令 $R_\beta=(I+\beta X)^{-1}X$，$\beta$ 为标量且分母非奇异。令 $T_\beta=R_\beta(G_v+\beta I)$。则

$$
J^{k+1}=R_\beta e_v+T_\beta J^k,\quad
I-T_\beta=(I+\beta X)^{-1}(I-XG_v).
$$

左乘 $I+\beta X$ 即为原方程。若沿用文献的无量纲材料 $\xi=\beta X(I+\beta X)^{-1}$，传播块对应 $I+G_v/\beta$。$\rho(AB)=\rho(BA)$ 允许在谱计算时交换两个完整因子。提问中的 $\rho(G_vR_\beta)$ 另列在表的 bare_gr 列，漏掉 $\beta R_\beta$ 一般会给出不同判决。例如亮模 $Q=500,\chi=10,y=1$ 时分别为 0.55371 和 1.02044。只看前者会误报收敛。若改变量，需同时改变右端和传播块。

对任一可交换标量模 $g$，$\rho<1$ 对应该模满足

$$
2\beta(\chi^{-1}-\operatorname{Re}g)>|g|^2-\chi^{-2}.
$$

这里 $\chi$ 实正且 $\beta\ge0$。若 $\operatorname{Re}g\ge\chi^{-1}$，非负实移位无法使其严格收缩。一般非交换情形用完整矩阵特征值，保守充分条件为 $\|R_\beta\|_2\|G_v+\beta I\|_2<1$。$\rho(GX)>1$ 仅否定对所有初值的 Born 级数收敛。线性系统可依然适定，DBIM 的材料更新由另一个非线性映射决定。

**Banach 与可达谱。** 对固定材料，所有上述迭代形如 $z_{k+1}=b+Tz_k$。对全部初值收敛到同一不动点当且仅当 $\rho(T)<1$。必要性由两条轨迹之差 $T^kh$ 在任一模上的行为得到。充分性可令 $\rho(T)<q<1$，构造 $P_q=\sum_{j\ge0}q^{-2j}(T^*)^j T^j$。Jordan 幂增长至多为多项式乘指数，级数收敛且 $P_q\succeq I$。$T^*P_qT=q^2(P_q-I)$，故在 $\|z\|_{P_q}$ 中是 Banach 收缩。若只问零初值与给定多右端 $b$，令 $\mathcal K=\operatorname{span}\{T^j b\}_{j=0}^{n-1}$（含各列）。收敛等价于 $\rho(T|_{\mathcal K})<1$，因为相邻差为 $T^kb$，其趋零即使 $T^k$ 在此有限维生成空间每个方向上趋零。这解释了暗模会在激励测试中漏检。临界半径 1 不保证全空间吸引。

[Zhong 与 Xu 2019，式 (9)–(16)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320915/) 的 CIE-I 在材料未知时使用确定性电流空间、截断 Fourier 辅助空间、逐源 Polak–Ribière 更新及材料最小二乘。其系数变化门是相对变化平方均值开方后小于 $10^{-3}$。它不是逐次套用上面的固定材料仿射映射，因而不能从后者推出阶段数。

## 4　Port-Cayley 的 PR 与 DR

沿用[仓库波变量推导](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/theory.html)的号约定。设 $\gamma>0$，$K=G_v+i\gamma I,\ L=I-i\gamma X$ 可逆。定义

$$
\psi=KJ,\quad U_c=(G_v-i\gamma I)K^{-1},\quad S=(I+i\gamma X)L^{-1}.
$$

$U_c$ 与端口闭环 $U$ 是两个不同的矩阵。波对 $E+i\gamma J=e_v+\psi,\ E-i\gamma J=e_v+U_c\psi$ 给出

$$
\psi^{k+1}=(1-\alpha)\psi^k+\alpha[(S-I)e_v+S U_c\psi^k],\qquad
(I-SU_c)K=2i\gamma L^{-1}(I-XG_v).
$$

等价的电流一步为 $J^+=J-2i\alpha\gamma K^{-1}L^{-1}(J-XE)$。该顺序与非交换材料兼容。加载背景求逆也能复用。若 $K_0=G+i\gamma I$，则
$$
K^{-1}=K_0^{-1}+K_0^{-1}B(I-UC K_0^{-1}B)^{-1}UC K_0^{-1}.
$$
由 Woodbury 得到，要求两次枢轴可逆，且 $K_0^{-1}$ 的应用仍要计费。用四步 GMRES 或其他有误差实现时，这个精确算子的谱不能替代实际误差审计。

**反射分裂的含义。** 在复空间取实内积，定义图 $A=\{(G_vJ,i\gamma J)\}$ 和 $D(u)=-i\gamma X(u+e_v)$。若 $\operatorname{Im}G_v,\operatorname{Im}X\succeq0$，两图单调，因两差的实内积分别为 $\gamma J^*\operatorname{Im}G_v J$ 与 $\gamma u^*\operatorname{Im}X u$。$I+A,I+D$ 满射，由 $K,L$ 的可逆性可见；$G_v$ 本身可以奇异。反射预解式 $2(I+A)^{-1}-I=U_c$，另一个为 $z\mapsto Sz+(S-I)e_v$。所以 $\alpha=1$ 为 Peaceman–Rachford，$\alpha=1/2$ 为 Douglas–Rachford。分裂定义可对照 [Giselsson 的反射算子与平均迭代](https://link.springer.com/article/10.1007/s11784-017-0417-1)。

**耗散、等号和有限步收缩。** 记 $T=SU_c$，展开平方差得

$$
I-T^*T=4\gamma\{K^{-*}\operatorname{Im}G_v K^{-1}
 + U_c^* L^{-*}\operatorname{Im}X L^{-1} U_c\}\equiv D_T .
$$

两项半正定时为非扩张，且 $K,L$ 自动可逆，因为 $\sigma_{\min} K\ge\gamma,\ \sigma_{\min} L\ge1$。若 $D_T\succ0$，一步二范数收缩因子为 $\sqrt{1-\lambda_{\min}(D_T)}$。若只半定，PR 严格谱收缩等价于

$$
\sum_{j=0}^{n-1}(T^*)^j D_T T^j=I-(T^*)^nT^n\succ0.
$$

证明。望远镜求和得等号。左侧有非零核向量 $u$ 时，$D_T^{1/2}T^ju=0$ 对前 $n$ 项成立，由 Cayley–Hamilton 对所有项成立，$\|T^j u\|$ 恒定，排除严格谱收缩。反之正定给出 $\|T^n\|<1$。这把无法被耗散看到的整条轨道和仅有单步零耗散的方向分开。

一般精确判据是 $\max_{\lambda\in\sigma(T)}|1-\alpha+\alpha\lambda|<1$。若 $T$ 非扩张，$0<\alpha<1$，唯有 $\lambda=1$ 能阻止严格谱收缩。由残差恒等式，原物理解唯一时已排除该值。若有不动点但不唯一，令 $h$ 为相对于任一不动点的误差，则
$$
\|h^+\|^2\le\|h\|^2-\alpha(1-\alpha)\|(I-T)h\|^2 .
$$
累加可知残差趋零，轨迹有界，有限维聚点必为不动点。以该聚点作参考，距离单调不增且有子列趋零，故全列收敛。无损暗模 $g=-0.5,\chi=2,\gamma=0.25$ 时 PR 模长为 1，DR 为 0.6。真正的材料共振 $g=1/\chi$ 时两者均为 1。若 $G_vv=Gv=gv,\ Xv=\chi v$ 且 $Cv=0$，该模波谱值 $(1+i\gamma\chi)(g-i\gamma)/[(1-i\gamma\chi)(g+i\gamma)]$ 不随负载改变。

## 5　逆问题与开放域的边界

- 固定材料收缩不能证明跨材料映射全局收敛。对无噪局部解、满列秩实 Jacobian $J_m$、固定 $\lambda>0$ 的未投影 LM，在精确零残差处一步导数为 $\lambda(J_m^TJ_m+\lambda I)^{-1}$。这是对正规方程微分得到的，条件满足时局部收缩；秩亏则核方向导数为 1。含噪、盒约束和改变阻尼的算法应另行判读。
- 缺少真实可切换端口时，可以构造数值参考，并用命题 1 的一般右端公式返回原物理。另一种方法对每个有独立掩码的源用 $G'_s=G-B_sU_sH_s,\ e'_s=e_s+B_sU_s y_s$，其中 $H_s,y_s$ 只含训练通道。此时 $e'_s+G'_sJ=e_s+GJ-B_sU_s(H_sJ-y_s)$。无噪、数据闭合时不变；有噪时把数据残差混入状态残差，改变优化几何。两种试验不能混称为实际接入无源电阻。
- 只有原频原方程复核过的材料和留出波用于判定。连续体无源不保证任意离散核都满足上面的半正定条件。FFT 对有限支撑的填零乘法是精确的；填零周期核的频谱可给压缩范数上界，不能直接当作有限窗特征值。


### 5.1　受限电流定理与可测的余项

令 $H$ 为数据算子，$G_v=G-FH$，$F$ 可以是 $BU$。若确定性电流子空间已保留 $H$ 的全部非零右奇异方向，令 $P_0$ 为投到 $\ker H$ 的正交投影。写 $J=J_d+P_0Z$，$HJ_d=D_v$。则

$$
(G_v-G)P_0=0,\qquad B+G_v J=(B-FD_v)+GJ.
$$

在命题 1 中 $H=C,F=BU$，右端恰为 $BT+GJ$。故可行电流的传播变化完全可由右端混合表示。对同一 $J_d$、同一辅助基、同一逐源权重与相同状态目标，任意材料处的可行残差、梯度与固定材料二次线搜索都相同。具体地，$P_0(G_v-G)^*=-P_0 H^*F^*=0$，所以正向与伴随同时抵消。按迭代次数归纳，相同初值与相同确定性更新规则给出逐步共轭的材料提案。把 CIE 的全空间谱半径作为这些提案的收敛因子便会失去依据。该定理没有说开路与加载的逐源数据和权重相同，$D_v$、$T$ 的改变一般不能删去。

若仅保留前 $r$ 个奇异方向、其余由 $P_r$ 提供，则
$$
\|(G_v-G)P_r\|_2\le \|F\|_2\sigma_{r+1}(H),\quad
\|B+G_vJ-(B-FD_v+GJ)\|_F\le\|F\|_2\|HJ-D_v\|_F .
$$
第一式由截断 SVD，第二式由残差恒等式。逐源数据补偿 $e'_s=e_s+F_sy_s$ 的差别正比于未闭合的测量残差；若闭合且搜索方向始终在核内，改变甚至完全消失。相反，Cayley 还需求 $K^{-1}$，$H P_0=0$ 不能推出 $HK_0^{-1}P_0=0$。所以受限 CIE 的结论不能直接移植到带投影的波迭代。

### 5.2　如何检验历史第一阶段的“发散”解释

取历史冻结端点 $X$，在 CPU 上用同模板 24³ 体积分算子的双精度实现做有限截面测试。此处不保证复现 GPU 单精度运算的逐位舍入。若 $E$ 为零填充等距嵌入，$\mathcal F$ 为酉 DFT，$\widehat G_\nu$ 为每个离散频率的三分量循环卷积块，则
$$
G+\beta I=E^*\mathcal F^*\operatorname{diag}_\nu(\widehat G_\nu+\beta I_3)\mathcal F E,\qquad
\rho(T_\beta)\le\max_j|R_{\beta,j}|\max_\nu \sigma_1(\widehat G_\nu+\beta I_3).
$$
这是上界，与有限窗谱不同。第二条独立界取非负矩阵 $M=|G+\beta I|\,|R_\beta|$（逐元绝对值），对任意逐元正向量 $w$，
$$
\rho(T_\beta)=\rho((G+\beta I)R_\beta)\le\max_i(Mw)_i/w_i .
$$
将 $\operatorname{diag}(w)$ 作相似变换并取无穷范数即可。当第一条上界超过 0.92 时，代码用绝对值卷积和七轮正权迭代，保留最紧所得界。全窗 Arnoldi 另报两组独立起点的 Ritz 模长和复残差。上界是离散核的代数不等式，浮点求值未使用区间算术。即使上界小于 1，也只排除该点固定材料的发散解释，不能反推未保存辅助步的材料、阶段系数或未见未来迭代。

### 5.3　比填零范数更紧的正算子证书

在 7.25 GHz，CubeSpheres 历史材料的简单循环上界为 1.523（Born）和 1.043（CIE），均不能裁决。以下估计利用高对比位置只占部分体积这一事实，不改变待测材料，也不裁去背景。

令 $D=R_\beta$ 是非负实标量体素对角阵，每格三分量重复。将 $H=G+\beta I$ 中的材料因子均分到两侧。用 $AB,BA$ 非零谱相同，定义 $Q=\mathcal F E$，$s_\nu=\sigma_1(\widehat G_\nu+\beta I_3)$，得到

$$
\rho(DH)=\rho(\sqrt D H\sqrt D)
\le \lambda_{\max}\big[\sqrt D\, Q^*\operatorname{diag}(s_\nu)Q\sqrt D\big].
$$

证明。取单位特征向量 $u$，记 $v=Q\sqrt D u$。$|\lambda|=|\sum_\nu v_\nu^*(\widehat G_\nu+\beta I_3)v_\nu|\le\sum_\nu s_\nu\|v_\nu\|^2$。取上确界即得，允许材料含零。右侧三个分量相同，可以只算一个分量。

对任一截值 $\tau\ge0$，以 $\tau+(s_\nu-\tau)_+$ 逐元上包络。记 $A$ 为 $s_\nu>\tau$ 的频点，$Q_A$ 为相应行，$V=\operatorname{diag}\sqrt{s_\nu-\tau}$ 在 $A$ 上的限制。只要 $t>\tau\max D_{jj}$ 且

$$
\lambda_{\max}\!\left[V Q_A\, D(tI-\tau D)^{-1} Q_A^* V\right]<1 ,
$$

便有 $\rho(DH)<t$。事实上，右侧上包络算子为 $\tau D+\sqrt D Q_A^*V^2Q_A\sqrt D$。将 $tI$ 减去它，再用 $(tI-\tau D)^{-1/2}$ 夹乘，正定性等价于上式。括号内核心是对 $D_{jj}/(t-\tau D_{jj})$ 补零 FFT，按两个保留频点的差取值，除以填零体素总数。大规模体素谱界变成小 Hermitian 矩阵的最大特征值测试。

[代码](verify_bound.py) 调整 $\tau$ 先保留至多 360 个频点，若上界超过 0.95 则扩至 760，超过或等于 1 的再试 1050。二分 12 次，只返回不等式通过的上端点。截值只调节证书的松紧，不影响反演或测量。每行保留 $t$、$\tau$、$\tau\max D$、频点数和 Schur 矩阵最大特征值。[首轮结果](results/t4_bound.csv) · [最终证书](results/t4_certified.csv)
