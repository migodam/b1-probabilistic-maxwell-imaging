# 端口能消掉哪一部分非线性

[实验与结论](REPORT_ZH.md) · [全波核推导、尾项和验证](DYAD_ZH.md) · [CIE-I 与 CSI](CURRENTS_ZH.md) · [复现入口](HANDOFF_ZH.md)

这里关心两件不同的事。第一，直接迭代场时，哪个模态仍会发散。第二，求材料时，最小二乘方向能否指向真材。先给连续全波结论，再给全可见模型的充要条件，最后说明有限端口为什么不继承那个条件。带有“亮块”的定理和九个材料矩的整数见证来自本项目 [P2-v2](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/THEORY_ZH.md) 和[亮块研究](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/THEORY_ZH.md)。这里重新给出完整推导，并单独检验全波延拓。

## 1　物理频率下界与首模

时谐量取 $e^{-i\omega t}$。记 $^T$ 为不共轭转置，$^*$ 为共轭转置。复数目标的内积取 $\langle U,V\rangle=\operatorname{Re}\operatorname{tr}(U^*V)$。矩阵的 $\operatorname{Re}$ 和 $\operatorname{Im}$ 分别取自伴实部和虚部。下文 $k=\omega/c$。介质无源取正虚部。传输与接收使用同向实测试函数，故互易用 $^T$。

**命题 1。** 对六面 PEC 长方体，最低非零横模频率为
$$
 f_{110}=\frac{c}{2}\sqrt{L_x^{-2}+L_y^{-2}},
$$
其中 $L_x,L_y$ 为最长两边。本腔为 $100\times107.5\times95$ mm。首模下仍存在受迫场。若接入宽边 $a$ 的均匀空气矩形波导，在传播距离 $l$ 上，TE$_{10}$ 的单向无反射传递量低于截止 $f_w=c/(2a)$ 时为
$$
 |H_w(f)|=\exp[-l\sqrt{(\pi/a)^2-(2\pi f/c)^2}].
$$
这是一个可使起步频带实际不可用的机制。

**证明。** 闭壁的 $E_j$ 沿自身方向展开为余弦、另外两向为正弦。波数指标至少有两项为正才有非零基函数，双旋度在给定指标处为 $|p|^2I-pp^T$。逐项最小化横向特征值即得首模。本例的 $z$ 向场为 $\sin(\pi x/L_x)\sin(\pi y/L_y)$ 的倍数。其受迫乘子为 $[(f_{110}/f)^2-\epsilon_b]^{-1}$，首模以下通常有限且非零。另有纵向乘子 $-1/\epsilon_b$。波导沿轴向没有闭壁量子化条件，代入横向波数 $\pi/a$ 和轴向传播常数 $k_z$ 得 $k_z^2=k^2-(\pi/a)^2$，取衰减支即得上式。独立发射和接收通路可再相乘。短段隧穿、局域探针、外部馈线杂模都需要各自建模。参看 [MIT 6.013 第 9 章](https://ocw.mit.edu/courses/6-013-electromagnetics-and-applications-spring-2009/MIT6_013S09_chap09.pdf)。本轮的端口是局域体积电流，示意波导只用于分析带宽限制。

## 2　连续耗散与空腔端口压缩

令 $K=k^{-2}\mathrm{curl}\,\mathrm{curl}$ 取 PEC 自伴实现。在 $\mathcal H=L^2(\Omega)^3$ 中，实正交嵌入 $P$ 的列为可加载的有限体积电端口。材料 $X$ 是有界实非负乘法算子，$\alpha=1+i\ell,\ell\ge0$。空腔 $\epsilon_b=1+i/Q$，$Q>0$。设
$$
 A=K-\epsilon_b I-\alpha X,\quad
 T=R_c+P^T A^{-1}P,\qquad R_c=I/3 .
$$
$R_c$ 是串联无损参考电抗的等效实项。令反馈强度为 $h\ge0$，$U_h=ih(I-ihR_c)^{-1}$。无反馈空腔体积核为 $G_0=A(0)^{-1}$。核用精确分布自项和 Ewald 分裂计算，推导在[全波核附录](DYAD_ZH.md)。称材料或端口格元投影为 $V$ 时，离散传播块是 $V^T G_0 V$。本文也允许有限秩 $VXV^T$，对应格元积分方程。自伴实部和耗散估计同样成立。

**定理 1。** 加载后的场预解式为
$$
 G_h=(A-PU_hP^T)^{-1}
 =A^{-1}+ih A^{-1}P(I-ihT)^{-1}P^T A^{-1}.
$$
且 $\|G_h\|_2\le Q$，任意本征方向的耗散下界含
$$
 Q^{-1}\|v\|^2+\ell\langle v,Xv\rangle+
 \frac{h}{1+(h/3)^2}\|P^T v\|^2 .
$$
这里是实频算子的虚部估计。频散下不能直接把它称作复频极点半宽。

**证明。** $-\operatorname{Im}(A-PU_hP^T)$ 恰是上列三项对应的算子。由 Cauchy 不等式，算子和伴随均以 $1/Q$ 为最小模下界。闭性保证值域闭，伴随核为零保证值域稠密，故有有界逆。若 $h>0$，以 $(U_h^{-1}-P^TA^{-1}P)^{-1}=ih(I-ihT)^{-1}$ 代入有限秩求逆恒等式即可，$h=0$ 由连续性。另由 $\operatorname{Im} A^{-1}=A^{-*}(-\operatorname{Im}A)A^{-1}$ 得 $\operatorname{Im}T\succeq0$。$I-ihT$ 的自伴实部至少为 $I$，确可求逆。对任意被动多端口反馈，若有效算子写为 $A-iPUP^T$、$\operatorname{Re}U\succeq0$，上述证明只须将第三项换为 $\langle P^Tv,(\operatorname{Re}U)P^Tv\rangle$。例如 $U=Y(I+r_sY)^{-1}$，$r_s>0$，以 $I+r_sY$ 作合同变换后为 $\operatorname{Re}Y+r_sY^*Y\succeq0$。再串无损实对称电抗只改变逆导纳的反自伴部，奇异情形可用正则极限或直接检验有效反馈。结论均针对闭环存在的端口。

**实频定量式。** 对空腔首模归一化实场 $v$ 取 $u=P^T v$，$z=f_{110}^2/f^2-1-i/Q$，把全部其余模态、纵向场和 $R_c$ 严格并入 $Z=T-uu^T/z$。记 $L=(I-ihZ)^{-1}$，$\mathcal D_h(T)=(I-ihT)^{-1}T$。则
$$
 \mathcal D_h(T)-\mathcal D_h(Z)
 =\frac{(Lu)(Lu)^T}{z-ih u^TLu},\qquad
 d_{\rm eff}(f)=Q^{-1}+h\operatorname{Re}(u^TLu).
$$
由 $T-Z$ 秩一，左乘 $I-ihT$ 和右乘 $I-ihZ$ 即可验证。去掉首模后其余被动，$\operatorname{Re}L=L^*(I+h\operatorname{Im}Z)L\succeq0$，故增量非负。它含实际场与电极重叠及非共振背景的反作用。分子也随 $h$ 缩小。真实极点在解析延拓后解分母为零，$Z$ 的频变不能丢弃。若 $Z$ 在原极点附近解析，$u\ne0$，以 $z$ 为局部坐标，隐函数定理给出零点 $z=ih\|u\|^2+O(h^2)$。因此
$$
 f(h)=f_{110}(1+i/Q)^{-1/2}
 -\frac{ih}{2} f_{110}\|u\|^2(1+i/Q)^{-3/2}+O(h^2).
$$
对本研究的 $Q\ge30$，一阶虚部严格为负。强加载、简并与暗场不能从这一局部结论外推。

## 3　同一个数据在不同参考下的方向

物理读出 $Z_p=R I-i g^2 T$，参考电阻为一。由 $S=(Z_p-I)(Z_p+I)^{-1}$ 长除，得
$$
 S=\frac{R-1}{1+R}I-\frac{2ih_0}{1+R}\mathcal D_{h_0}(T),
 \quad R=.005,\quad h_0=g^2/(1+R)=.1 .
$$
$\operatorname{Re}Z_p\succeq0$ 保证 $I-S^*S\succeq0$，用 $Z_p+I$ 作合同变换即得 $4\operatorname{Re}Z_p$。先还原到 $T_{h_0}$，再施加虚拟增量 $\Delta$。无源标量归一负载 $r_L$ 给 $h=g^2/(R+r_L)$，故 $h\le20.1$，超过者只作数学诊断。

**定理 2（双侧变换与方向证书）。** 写 $L_U=(I-i\Delta U)^{-1}$。有
$$
 \mathcal D_s(\mathcal D_t(U))=\mathcal D_{s+t}(U),\quad
 \mathcal D_\Delta(U)-\mathcal D_\Delta(V)=L_U(U-V)L_V,\quad
 \mathrm d\mathcal D_\Delta(U)[H]=L_U H L_U .
$$
第一式化简分母即得，第二式两边左乘 $I-i\Delta U$、右乘 $I-i\Delta V$ 即得，取极限得第三式。故精确数据可逆，解集合保持。$U,V$ 都被动且 $\Delta\ge0$ 时两个逆的 2 范数至多一，Frobenius 噪声不放大。对一般噪声 $N$，只需 $\Delta\|N\|_2<1$ 即可由最小奇异值扰动得
$$
 \|\mathcal D_\Delta(U+N)-\mathcal D_\Delta(U)\|_F
 \le\frac{\|N\|_F}{1-\Delta\|N\|_2}.
$$
这个界为绝对量。逆变换、归一化后相对误差和 Fisher 信息不由此改善。若对可逆变换使用精确推前似然，似然只差与材料无关的观测雅可比。本方法改变的是拟合度量和迭代路径。

在一个物理参考下写
$$
 W=(I-G\alpha X)^{-1}B,\qquad U=D_0+B^T\alpha XW .
$$
此处 $G,B,D_0$ 含训练口物理加载，$X$ 已在三个电分量上复制。取 $P_x=WL_U$。材料方向 $a$ 的数据切线为
$$
 J_\Delta a=P_x^T\alpha\,\mathrm{diag}_3(a)P_x.
$$
对 $W$ 求导得到 $\mathrm dW=(I-G\alpha X)^{-1}G\alpha\,\mathrm dX W$，利用 $G^T=G$ 合并 $B^T$ 后得 $\mathrm dU=W^T\alpha\,\mathrm dXW$，再用双侧式。对同一模型两个材料，用预解式之差代替导数得到精确弦
$$
 E=\mathcal D_\Delta(U_\star)-\mathcal D_\Delta(U)
   =P_x^T\alpha(X_\star-X)P_\star .
$$
同一端口子集的两侧可只取该子集的列。异网格或含噪时直接以实际变换后的观测计算 $E$，不可假设最后的双场恒等式仍精确。

取 $a=x_\star-x$，$j=J_\Delta a$。把多频以同样的正平方根权堆叠，有
$$
 -F'[a]/2=\langle j,E\rangle
 =(\|j\|^2+\|E\|^2-\|E-j\|^2)/2,\qquad F=\|E\|^2 .
$$
因此 $\|E-j\|^2<\|j\|^2+\|E\|^2$ 是朝真值严格下降的充要条件。它只测一阶方向。若干净内积大于 $\|j\|\|\delta E\|$，噪声或异网格误差不改变正号。若原内积小于负的同一阈值也保持负号。该证书按固定权使用，数据决定权时在实际权下比较。数据余弦除以 $\|j\|\|E\|$。材料余弦除以 $\|J_\Delta^*E\|_{\mathbb R}\|a\|$，实材料的伴随取实部。两者同号，数值一般不同。TV 在均匀初值梯度为零。变量受盒约束后，投影方向仍需检查。


**单通道的可解释条件。** 若只让一个实材料自由度沿固定秩一方向变化，取基点处加载核在该方向的二次型 $g_\Delta$，测试场行向量 $p^T$。由秩一求逆，对增量 $t$ 有
$$
 E=\frac{\alpha t\,pp^T}{1-\alpha t g_\Delta},
 \quad j=\alpha t\,pp^T,\quad
 \langle j,E\rangle=\|j\|^2
 \frac{1-t\operatorname{Re}(\alpha g_\Delta)}{|1-\alpha t g_\Delta|^2}.
$$
在 $j\ne0$ 且分母不为零时，翻正恰要求 $t\operatorname{Re}(\alpha g_\Delta)$ 由大于 1 变为小于 1。设实 $\alpha=1$、$g_\Delta=(b-id)^{-1}$、$0<b<t$，则恰要求 $d^2>b(t-b)$。尖峰附近窄带并不意味着总有反向更新，$b<0$ 时这个标量模型没有该反向机制。

**有限可见性的极限。** 对可逆端口块 $U$，$\mathcal D_\Delta(U)=(U^{-1}-i\Delta I)^{-1}$。若 $\Delta>\|U^{-1}\|$，级数展开给
$$
 \mathcal D_\Delta(U)=\frac{i}{\Delta}I+\frac{U^{-1}}{\Delta^2}+R,\qquad
 \|R\|\le\frac{\|U^{-1}\|^2}{\Delta^3(1-\|U^{-1}\|/\Delta)} .
$$
于是两侧变换的差乘 $\Delta^2$ 趋于端口逆之差。直接可见的全块逆对材料仿射，隐藏量存在时即使没有串联电抗，端口逆也是 Schur 补 $A_{11}-A_{12}A_{22}^{-1}A_{21}$，非线性仍在 $A_{22}^{-1}$。例如 $A_{11}=-i,\ A_{12}=A_{21}=1,\ A_{22}=1-x-0.1i$，取 $x=0$、$x_\star=2$。端口逆沿真方向的切线为 $-2/(1-0.1i)^2$，端口逆之差为 $2/1.01$，内积为负。级数在基点邻域一致可微，故充分大的 $\Delta$ 仍会指错。这直接排除“所有可见量足够耗散就能消掉内部跳周”的命题。

## 4　软化电流及其准确导数

按频、按主动组单独设 $e=\mathcal D_\Delta(U)-U_{\rm data}$，$L_x=I-i\gamma\alpha X$，$C=P_x^TL_x$。$z$ 为每个源在全部电分量上的复电流缺陷。最小化
$$
 \Phi(x,z)=\|e-Cz\|_F^2+\tau^{-1}\|z\|_F^2 .
$$
$\tau=0$ 取 $z=0$。令 $K_c=I+\tau CC^*$，$y=K_c^{-1}e$。则
$$
 z=\tau C^*y,\quad e-Cz=y,\quad F(x)=\min_z\Phi(x,z)=\langle e,y\rangle .
$$
第一式代入 $(I+\tau C^*C)z=\tau C^*e$ 即为唯一解。后两式由相减、代入即得。$L_x$ 内的 $i$ 代表复波移位，为软缺陷定义物理单位。经典 CIE-I 的实移位和状态残差另见[算法附录](CURRENTS_ZH.md)。

写 $G_x=(I-G\alpha X)^{-1}G$，$G_{\Delta,x}=G_x+i\Delta P_x W^T$。由对称性 $P_xW^T=WL_UW^T$，两核均对称。对 $P_x=WL_U$ 求导，用第 3 节 $\mathrm dU$ 得 $\mathrm dP_x=G_{\Delta,x}\alpha\,\mathrm dX P_x$。因此
$$
 \mathrm dF=2\langle y,P_x^T\alpha\,\mathrm dX
 (P_x-G_{\Delta,x}L_x z+i\gamma z)\rangle .
$$
确实，最优点 $\partial_z\Phi=0$，只需求固定最优 $z$ 时的偏导。$-\mathrm d(Cz)$ 依次给出负的传播项和正的 $i\gamma z$。若 $K_c=LL^*$，用 $L^{-1}$ 左乘残差与上述括号所定义的线性化矩阵，即得相同梯度。用该线性化矩阵的 Gram 作 LM 正定近似，省略了曲率和最优电流对度量的高阶影响。不是对冻结 $C$ 的朴素加权。实装见 [fast.py](fast.py) 的 `Task.reduced`。

## 5　全可见亮块的临界线

**定理 3。** 考虑任意有限维自伴 $H$，直接观测所有自由度。$0\preceq X,X_\star\preceq rI$、$r>0$，$d=1/Q+h>0$，$\alpha=1+i\ell$，$\gamma>0$，$\tau\ge0$。令
$$
 A=H-idI-\alpha X,\quad L=I-i\gamma\alpha X,\quad
 T=A^{-1},\quad U=A_\star^{-1},\quad C=TL.
$$
在上节目标中取 $e=T-U$。当 $\ell=0$ 时，存在与 $H$、真材无关的 $\gamma>0$，使每一此类亮块及每个包含真材的闭凸可行子集上，从任意可行点出发以充分小的固定步长作投影梯度迭代均收敛到真材，当且仅当
$$
 \boxed{(1/Q+h)^2+\tau>r^2/4.}
$$
步长允许依赖 $\|H\|$。此处 $h$ 是对所有亮模等量施加的阻尼。它和第 2 节有限电极的端口系数须经重叠标定才可比较。

**证明的第一步，锐下界。** 令 $D=X_\star-X$，$B=AA^*+\tau LL^*$，$E=I-AU$，$Y=B^{-1}E$。因 $I+\tau CC^*=TBT^*$，消元得 $F=\langle E,Y\rangle$。对 $D$ 求导，$A'=A_\star-A$，$L'=L_\star-L$，$E'=-E$，$B'=2K-2B$，其中 $K=\operatorname{Re}(A_\star A^*+\tau L_\star L^*)$。导数为 $2\langle E',Y\rangle-\langle Y,B'Y\rangle$，从而
$$
 -F'[D]/2=\operatorname{tr}Y^*KY .
$$
以 $M=(X+X_\star)/2,\ a=1+\ell^2,\ c=a(1+\tau\gamma^2)$ 表示中点。交叉项取自伴部后消去，且将两端点的 $X^2\preceq rX$ 相加除二得到
$$
 K=A(M)A(M)^*+\tau L(M)L(M)^*-\tfrac14 cD^2,\qquad
 D^2/4\preceq rM-M^2 .
$$
对单位向量 $v$ 设 $s=v^*Mv$，则 $v^*M^2v\ge s^2$。只取 $v^*A(M)v$ 的虚部平方，再展开 $L(M)L(M)^*$，得到
$$
 K\succeq mI,\quad
 m=\min_{0\le s\le r}\{(d+\ell s)^2+\tau(1+2\gamma\ell s+\gamma^2as^2)-c s(r-s)\}.
$$
给定极小点 $s$，取二维 $M=\operatorname{diag}(s,r-s)$，$D/2$ 仅有两个相等的非对角元 $\sqrt{s(r-s)}$，$H=\operatorname{diag}(s,0)$。两个端点 $M\pm D/2$ 均有谱 $\{0,r\}$，第一坐标上所有不等式取等。因此这是统一矩阵下界的锐值。对特定 $Y$，$m\le0$ 本身不能判定失败。

**第二步，收敛与噪声。** 设 $m>0$，取
$$
 M_A=\|H\|+d+|\alpha|r,\quad M_L=1+\gamma|\alpha|r,\quad
 b=M_A^2+\tau M_L^2,\quad u=\frac{|\alpha|}{d(d^2+\tau)} .
$$
由 $E=-\alpha DU$，$B\succeq(d^2+\tau)I$ 得
$$
 \frac{|\alpha|\|D\|_F}{b M_A}\le\|Y\|_F\le u\|D\|_F,
 \qquad \|Y\|_2\le ur .
$$
右端利用 $-rI\preceq D\preceq rI$。任意单位 Frobenius 自伴方向 $Z$ 给出
$$
 F'[Z]=2\langle Y,\alpha Z U\rangle+
 2\langle Y,\alpha Z(A^*+i\tau\gamma L^*)Y\rangle .
$$
逐项取界，得 $\|\nabla F\|_F\le C_0\|D\|_F$，$\langle\nabla F,X-X_\star\rangle\ge\mu\|D\|_F^2$，其中
$$
 C_0=2|\alpha|u[d^{-1}+(M_A+\tau\gamma M_L)ur],\qquad
 \mu=2m|\alpha|^2/(b M_A)^2 .
$$
闭凸投影不增距（两投影变分不等式相加即得），且真值可行。于是
$$
 \|\Pi(X-t\nabla F)-X_\star\|_F^2
 \le(1-2t\mu+t^2C_0^2)\|D\|_F^2 .
$$
取 $0<t<2\mu/C_0^2$ 得到到真材的几何收敛及唯一驻点。该估计只控制到真材的距离。若 $U=A_\star^{-1}+N$，则 $E'=-E-A_\star N$。在约束驻点 $F'[D]\ge0$，故 $m\|Y\|_F\le M_A\|N\|_F$。再对 $E=-\alpha D A_\star^{-1}-AN$ 取界，得到
$$
 \|D\|_F\le M_A^2(1+b/m)\|N\|_F/|\alpha|.
$$
这里的 $N$ 已经换到相同观测参考。

**第三步，充要性。** 无材料损耗时记 $p=\tau\gamma^2$。极小点为 $r(1+p)/(2+4p)$，代入得到
$$
 m=d^2+\tau-\frac{r^2}{4}\left(1+\frac{p^2}{1+2p}\right).
$$
若严格大于临界值，选足够小的 $\gamma>0$ 即可。若 $d^2+\tau\le r^2/4$，取一维 $H=r/2,\ X_\star=r,\ X=0$。对所有 $\gamma$，此时 $K=d^2+\tau-r^2/4\le0$，故 $F'[D]\ge0$，每个正步长都将起点投影回零。等号也失败。证毕。

上述证明没有覆盖固定大 $\gamma$、任意非均匀端口、TV 偏差或变步长 LM。在实际 Split 中两个手段不同时开启，不能把同一时刻的阻尼和软化量相加来声称越过这条界。


## 6　谱半径、有限步放大与严格暗模

**定理 4。** 对给定实非负材料算子 $V$，考虑物理场 $E=B+\alpha GV E$。令 $q=VE$，则对任意 $\beta\ge0$
$$
 q=R_\beta B+T_\beta q,\quad
 R_\beta=V(I+\beta V)^{-1},\quad
 T_\beta=R_\beta(\alpha G+\beta I).
$$
两边乘 $I+\beta V$ 消去同一项 $\beta Vq$ 即得。有限维中，从每个初值向唯一解收敛当且仅当 $\rho(T_\beta)<1$。误差恰为 $T_\beta^k e_0$，Jordan 块幂展开给充分性，取模长不小于一的本征向量给必要性。若 $\rho<\eta<1$，则
$$
 \|v\|_\eta=\sup_{k\ge0}\eta^{-k}\|T_\beta^k v\|_2
$$
有限，与欧氏范数等价且迭代在此范数为 Banach 压缩。无限维中相同谱半径条件由谱半径公式保证算子范数几何收敛，一般不能从逐点收敛倒推严格谱隙。CIE-I 的材料和电流交替也不等于这个线性迭代。

**非正规反例。** 取 $A=\left[\begin{smallmatrix}-i(d+a)&b\\b&-id\end{smallmatrix}\right]$，$b,d>0$，$a\ge0$，$G=sA^{-1}$，$V=\chi I$，$\ell=0$。两极点由二阶特征方程给出
$$
 -i(d+a/2)\pm\sqrt{b^2-a^2/4}.
$$
设 $u=\chi/(1+\beta\chi)$。$a\le2b$ 时，
$$
 (\rho/u)^2=\beta^2+\frac{s^2+2\beta s\sqrt{b^2-a^2/4}}{b^2+d^2+da}.
$$
分子非增、分母严格递增。$a>2b$ 时，右侧变为 $\beta^2+s^2/(d+a/2-\sqrt{a^2/4-b^2})^2$，分母内的一次量严格递减。因此最小半径恰在 $a=2b$。此时 $A=-i(d+b)I+N$，$N^2=0,\ N\ne0$，于是 $T=\lambda I+cN$，$T^k=\lambda^kI+kc\lambda^{k-1}N$。有限步范数可以先增后降。对任意 $k$，有 $\|T^k\|\le|\lambda|^k+k|c||\lambda|^{k-1}\|N\|$，反三角不等式给对应下界。实际要抑制瞬态，可直接对所需步数最小化峰值，或约束峰值再优化半径。

[数值见证](mechanism.py)沿用 P2 的四维算例，$b=.2,d=.001,s=.05,\chi=10,\beta=.6$，另两条对角线为 $-.7-id-ia/16,-.8-id$。负载 $a=Y/(1+.25Y)$。在 $Y=4/9$ 与 $.6+.5i$ 间换参考，$\rho$ 从 .92789 增至 .92849，零至 48 步峰值从 3.78265 降至 1.35102，48 步从 1.00793 降至 .03283。证明了半径与有限步放大的排序可以相反。[全部幂范数](evidence/transient.csv)

**定理 5（连续 PEC 的不可控频带）。** 若 $K$ 某个横模本征空间的维数为 $m$，加载端口秩为 $p<m$，则限制其上的 $P^T$ 至少有 $m-p$ 维核。对这些暗场，任意满足第 2 节条件的端口反馈均保留同一空腔特征值
$$
 g=(f_0^2/f^2-1-i/Q)^{-1}.
$$
若均匀对比度 $\chi$ 充满腔体，或材料在其中保留公共本征向量且其本征值为 $\chi$，则
$$
 \rho(T_\beta)\ \ge\ \frac{\chi}{1+\beta\chi}|\alpha g+\beta|.
$$
**证明。** 秩零度定理给维数。选非零 $v$，反馈项右端含 $P^Tv=0$，因此 $G_hv=gv$。$Vv=\chi v$ 时 $R_\beta v=\chi v/(1+\beta\chi)$，代入即得。若只是 $P^Tv=0$ 而不保持本征方向，则二次作用可能重新耦合。暗模也可能不被给定源激发。

**全波显式例。** 正方体内取平方指标和为 66 的 $(1,4,7)$ 和 $(4,5,5)$。前者六个互异排列、后者三个，每组有两种正交横向极化，故 $m\ge18$。任意 16 个端口至少剩两个严格暗方向。取 $Q\ge30,\ 0\le\ell\le.01,\ 3\le\chi\le11,\ 0\le\beta\le6$。只要
$$
 \frac{f_0}{\sqrt{1+1/Q}}\le f\le\frac{f_0}{\sqrt{1-1/Q}},\qquad
 f_0=c\sqrt{66}/(2L),
$$
写 $w=Q(f_0^2/f^2-1)$，则 $|w|\le1$，$\operatorname{Im}(\alpha g)=Q(1+\ell w)/(1+w^2)\ge14.85$。从而 $\rho\ge(3/19)14.85>2.34>1.01$。这是完整连续算子上的带宽，使用了整腔均匀或公共不变模条件。实验主腔并非这个立方体，也未假设 12 件局部目标保留该子空间。

## 7　混合材料的整数证书及其边界

**定理 6。** 在有限 $n$ 维中，取正交投影 $P_d$，$G=gP_d+G_\perp$，两块交乘为零，$\operatorname{Im}G_\perp\succeq Q^{-1}G_\perp^*G_\perp$。材料不必与 $P_d$ 对易。设 $R=R_\beta,\ \beta/\alpha=p-i\eta,\ r=\|R\|,\ W=P_d RP_d$，定义
$$
 a=(\operatorname{Im}g)\operatorname{tr} W,\quad b=(\operatorname{Im}g)\|W\|_2,\quad
 t=\rho(T_\beta)/|\alpha|,\quad E=nt+\eta\operatorname{tr}R-a .
$$
则
$$
 E\ge0,\qquad
 (b-\eta r)_+^2\le nt^2+
 \left(\sqrt{QrE}+|\operatorname{Re}g|\,\|W\|_F+p\|R\|_F\right)^2 .
$$
**证明。** 由 $\det(I-AB)=\det(I-BA)$，即使 $R$ 奇异，$T_\beta/\alpha$ 和 $Z=R^{1/2}(G+(p-i\eta)I)R^{1/2}=A+iB$ 同谱，这里 $A,B$ 自伴。记 $D=R^{1/2}G_\perp R^{1/2}$。取迹，用每个特征值虚部至多 $t$ 得
$$
 0\le\operatorname{tr}\operatorname{Im}D\le E,\qquad
 \|D\|_F^2\le r\operatorname{tr}(RG_\perp^*G_\perp)\le QrE.
$$
$R^{1/2}P_dR^{1/2}$ 与 $W$ 有相同的非零谱。用自伴部的三角不等式上界 $\|A\|_F$，得到右边括号。$B$ 中另有正半定的 $\operatorname{Im}D$，故 $\|B\|_F\ge(b-\eta r)_+$。最后，$-nt^2\le\operatorname{Re}\operatorname{tr}Z^2=\|A\|_F^2-\|B\|_F^2$。移项得证。第 2 节对补空间的耗散估计用逆作合同变换，恰好给出所需的 $G_\perp$ 不等式。

**对已有 26 模材料矩的严格复核。** $P_d=ee^T$ 取第 17 模，与第 16 模在 $(1,1,2)$ 简并，只有前 16 模直驱。$f_0^2=(9/4)(1+(25/27)^2+(100/47)^2)$ 以 GHz² 计。取 $Q=500,\ell=.006/f$。九件[存档矩](witness/evidence/moments.npz)以二进有理数精确对称化。对全部合格被动端口，有
$$
 3.78970\le f\le3.79044\ {\rm GHz},\quad 0\le\beta\le6
 \quad\Longrightarrow\quad \rho(T_\beta)>1.01 .
$$
证明如下。两个端点代入并用单调性得 $Q|f_0^2/f^2-1|\le.1$，$\ell\le.0016$。假设半径至多 1.01，则 $t\le1.01,\ \eta r\le.0016$，且 $b=a\le K=26(1.01+.0016)$。于是 $|\operatorname{Re}g|\|W\|_F\le.1K,\ p\|R\|_F\le\sqrt{26}<5.10$。在如下各闭区间 $[l,h]$ 上，$R_\beta\succeq R_h$ 由标量谱函数单调性得到。

| $l$ | $h$ | $w_0$ |
|---:|---:|---:|
|0|4.5|.0544|
|4.5|5.5|.0498|
|5.5|5.75|.0487|
|5.75|6|.04784|

按行检验 $V\succ0$ 和
$$
 \begin{bmatrix}I+hV&e\\e^T&1-hw_0\end{bmatrix}\succ0 .
$$
Schur 补给 $e^TR_he>w_0$。具体检验把全部有理数乘共同正分母，以整数消元算顺序主子式。第 $k$ 步按相邻子式恒等式把余块元素更新为“主元乘当前元素减交叉项乘积”除以前一步主元，初始分母为一。各步整除，所有主元为正，Sylvester 判据给正定。置 $a_0=500w_0/1.01$。第一行 $a_0>K$ 矛盾。其余三行用 $r\le1/l$，上述必要式要求
$$
 (a_0-.0016)^2\le26(1.01)^2+
       \left(\sqrt{500(K-a_0)/l}+.1K+5.10\right)^2 .
$$
分别展开，先确认移去有理项后左侧为正再平方，三行均严格违反。[可运行整数证明](witness/no_load.py)及 [36 个正余量](witness/evidence/exact_floor.csv)给出所有矩阵的检验。该结论精确适用于这份存档离散问题。连续定理 5、离散定理 6 和实际主组联合成绩各有独立前提。

## 8　硬件、材料网格和盲测边界

**覆盖。** 将十六个端口标为 $\mathbb F_4^2$ 中的点，$\mathbb F_4=\mathbb F_2[a]/(a^2+a+1)$。用 $x=b$ 与 $y=mx+b$ 的直线采集。每对异点有且只有一条线经过，故 20 隙恰好盖住 $\binom{16}{2}=120$ 对。每隙至多含 6 对，20 是在这个直接测量合同下观测任意互易非对角矩阵所需的最小隙数。少测一对就可只改这个对称元素而不改变任何读数，在严格无源矩阵内小扰动仍无源。重建特定材料未必需要每一对。非主动口全程匹配，故每隙实测是同一匹配矩阵的主子块。非对角元素原样拼接，自项平均五次，最后仍按逐隙原始波评分。$\mathcal D_\Delta$ 一般不与取子块交换，故逐隙阻尼与拼接后阻尼是物理上可区分的实验。

**体积门。** $P_n$ 是体积平均的正交投影。粗网格任意输出满足
$$
 \|x-x_\star\|_{L^2}^2
 =\|x-P_n x_\star\|_{L^2}^2+\|(I-P_n)x_\star\|_{L^2}^2 .
$$
第二项确定不可降低的相对误差下限。对体积分数 $b_j$ 表示的真实支撑，选 $k$ 个等体积格元的 IoU 随交体积严格递增。将 $b_j$ 降序排列，最大可能值即
$\max_{k\ge1}\sum_{j\le k}b_j/(\sum_j b_j+k-\sum_{j\le k}b_j)$。代码在两网格切分的公共细分上精确体积加权。对两套真值波 $y_a,y_b$ 和扣空场幅值 $d_a,d_b$，同一个预测要使二者相对误差均 $<t$，三角不等式要求 $\|y_a-y_b\|<t(d_a+d_b)$。这可排除某些跨网格共同门，不能据此用真值选择参数。

