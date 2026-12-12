# 有限端口、波残差与强散射反演

**续验增加了四个结果。** [材料投影不动点定理](resonance/THEORY_ZH.md)给出全可见亮块的统一锐界、严格下降和噪声扰动范围，分离 114 模隐场的非仿射余项，构造不同高对比材料的等端口响应，并证明两个网格共用一份波预测时能达到的最小最坏误差。另见[开域变网格读出](synthetic2/THEORY_ZH.md)与[实测源组度量](fresnel2/THEORY_ZH.md)。

这里分析有限维、功率和体积权已吸收进坐标的系统，沿用母文 $e^{-i\omega t}$ 约定。互易写普通转置 $T$，范数、数值域及功率写共轭转置 $*$。材料可以是含损耗的对角阵 $X$，合成开放体为 $X=(1+0.02i\,3/f)\operatorname{diag}(x)$，分量按电场三方向重复。$\operatorname{Im}A=(A-A^*)/(2i)$。下文给出精确线性结论和带假设的非线性结论。实验数据与裁决见 [总报告](REPORT_ZH.md)。

## 1　先分清三个迭代

给定入射矩阵 $B$，定义 $F=XB$、$A=I-XG$、$AJ=F$。体电流 $J$ 的 Born 步是 $J^+=F+XGJ$，与场空间的 $GX$ 有相同非零谱。CIE 的一个精确重排是
$$
 R_\beta=(I+\beta X)^{-1}X,\qquad
 J^+=R_\beta B+R_\beta(G+\beta I)J.
$$
若移位作用于实 $x$，令 $X=\alpha x$，改用 $J/\alpha$ 和 $\alpha G$。裸 $G R_\beta$ 不是该重排的迭代矩阵。对任一仿射迭代 $u^+=Tu+b$，全初值趋于同一固定点当且仅当 $\rho(T)<1$。充分性由 Jordan 块幂衰减给出。必要性取任一模大于等于一的特征方向。若 $\|T\|_2$ 大于一但 $\rho<q<1$，则 $\|u\|_q=\sup_{j\ge0}q^{-j}\|T^ju\|_2$ 有限，与原范数等价，且 $\|Tu\|_q\le q\|u\|_q$，可用 Banach 定理。

三维 CIE-I 交替改变电流和材料，DBIM-LM 又是带线搜索或信赖域的非线性迭代。即使 Born 半径远大于一，直接分解或 Krylov 仍可能给出准确切线。反过来，正演误差降到机器精度也不能证明材料唯一。三维反演公式的文献依据为 [Zhong 等的三维 CIE-I 论文](https://doi.org/10.3390/jimaging5020027)，此处的固定材料 CIE 测试和原论文反演基线分列。

## 2　精确还原与一个完整端口子空间定理

令 $G_v=G-BUC$，$C=\kappa B^T$，$U=(I+Y Z_0)^{-1}Y$。因 $A_v=I-XG_v=A+FUC$，
$$
 T_p=I-UCJ_v,\quad J_o=J_v T_p^{-1},\qquad
 F-AJ_o=(F-A_vJ_v)T_p^{-1}.
$$
直接右乘 $T_p$ 即证。这里只要 $T_p$ 可逆，近似迭代也成立。因此必须监控恢复放大。精确解时，开路端口增量 $CJ_o$ 决定每个真实码的电流、阻抗和波。唯一解且逆存在的端口参考不会增加信息。

**定理 1（共同块空间和二次残差差异）。** 记 $L=UC$。设 $M$ 是各参考共用的固定可逆右预条件器，以全部 $F$ 列和零初值启动。每一阶都有
$$
 {\cal K}_k(A_vM,F)={\cal K}_k(AM,F),\qquad
 {\cal K}_k(S,F)=\operatorname{span}[F,SF,\ldots,S^{k-1}F].
$$
设 $V$ 是 $M{\cal K}_k$ 的满列秩基，$D=AV$，$H=LV$。记 $Y=D^\dagger F$、$E=F-DY$，以及
$$
 Y_v=(D+FH)^\dagger F,\qquad \hat Y=Y_v(I-HY_v)^{-1}.
$$
当 $D,D+FH$ 满列秩且所需小矩阵可逆时，
$$
 \boxed{\ \hat Y-Y=(D^*D)^{-1}(I+H^*Y^*)^{-1}H^*E^*E\ } .
$$
于是 $\|\hat Y-Y\|_F\le\sigma_{\min}(D)^{-2}\|(I+H^*Y^*)^{-1}H^*\|_2\|E\|_F^2$，且
$$
 \|F-D\hat Y\|_F^2=\|E\|_F^2+\|D(\hat Y-Y)\|_F^2 .
$$

**证明。** 每次乘 $A_vM$ 与 $AM$ 的差都在 $\operatorname{ran}F$，两边相互包含，归纳即得。加载最小二乘的正交条件右乘 $(I-HY_v)^{-1}$ 给出 $(D+FH)^*(F-D\hat Y)=0$。代入 $F=DY+E$、$D^*E=0$ 并整理即得方框式。最后一式为正交分解。证毕。

该定理给出比极点图更直接的否证。在相同完整块子空间里，按原残差最小化的开路解已达最优，加载后再恢复不可能进一步降低原残差。二次差异的系数会在病态时放大。该结论不含换参考后随之变化的 $M_v$、截断的单列或标量混合、舍弃方向和有限精度重启。[独立验证](wave/subspace.py)用六个非正规系统、每个十五阶核对投影差和两个恒等式。完整块 Krylov 与矩阵多项式的背景见 [Simoncini 与 Gallopoulos](https://www.sciencedirect.com/science/article/pii/0024379595000933)。

## 3　耗散、严格暗模和非正规瞬态

考虑参考归一化互易腔
$$
 A_0=H-\omega I-iD,\quad G=sA_0^{-1},\quad B=i\sqrt{s}A_0^{-1}W,
 \quad C=iB^T,\quad Z_0=rI-iW^TA_0^{-1}W .
$$
$H,D,W$ 实，$H,D$ 对称，$D\succeq0$。用 Woodbury 公式，
$$
 G_y=s[H-\omega I-i(D+aWW^T)]^{-1},\qquad a=y/(1+ry).
$$
被动 $y$ 满足 $\operatorname{Re}a=(\operatorname{Re}y+r|y|^2)/|1+ry|^2\ge0$。对任一单位右特征向量 $u$，极点半宽为 $u^*Du+\operatorname{Re}a\|W^Tu\|^2$，实频偏移含 $\operatorname{Im}a\|W^Tu\|^2$。若 $D+\operatorname{Re}aWW^T\succeq dI$ 且 $d>0$，用 $|v^*A_yv|\le\|A_yv\|$ 对单位向量取下确界，得 $\|G_y\|_2\le s/d$。只凭每个极点有负虚部无法把 $d$ 换成最小极点半宽。

**标量相图。** 一条独立谐振线在原谐振频率上，设 $s=.05,r=.25$，$D=1/(2Q)$，实耦合 $w$，均匀实材料 $\chi>0$，$\beta=.6$，实 $0\le y\le4$。半宽 $d_y=1/(2Q)+w^2y/(1+ry)$，故
$$
 \|G_y\|_2=s/d_y,\quad \rho_{\rm Born}=\chi s/d_y,\quad
 \rho_{\rm CIE}=\frac{\chi}{1+\beta\chi}\sqrt{\beta^2+(s/d_y)^2}.
$$
严格收缩等价于 $d_y>d_c=s/\sqrt{\chi^{-2}+2\beta/\chi}$。开路未过门时，存在过门参考当且仅当 $2w^2>d_c-1/(2Q)$。等号只到单位圆。$Q=500,\chi=10$ 时 $w_c=0.26237$，$w=.4$ 从 71.43371 降至 0.88556。此最优性指规定的实导纳区间。

**严格暗模。** 若 $Cv=0$，则 $G_yv=Gv$。要保持迭代特征值还需要相应不变性。例如 $Gv=gv, Xv=xv$，且波移位在该子空间为标量，则上述 Born、CIE 和波迭代各自保留其该模特征值。把一条 $w=0$ 的共振线直和到亮模，给出任何参考下 $\rho_{\rm CIE}\ge71.43371$ 的反例。仅测端口激励可能完全不激发此模。仅有 $Cv=0$ 时若 $G$ 或材料把它旋入可见方向，则二次作用已可能不同。对不满秩的完整腔也不能由 $W^Tu=0$ 就断言某个物理模一定暗，需同时是内部不变模。

**非正规反例和设计。** 混合二模用 $H-\omega I$ 两个对角元零、非对角 $b=.2$，仅第一模受反馈，$D=dI$。实 $a$ 的极点偏移为
$$
 -i(d+a/2)\ \pm\sqrt{b^2-a^2/4}.
$$
对 $a<2b$，$\rho_{\rm CIE}$ 的平方除以材料因子平方等于
$\beta^2+[s^2+2\beta s\sqrt{b^2-a^2/4}]/(b^2+d^2+da)$，严格下降。过临界后转为 $\beta^2+[s/(d+a/2-\sqrt{a^2/4-b^2})]^2$，严格上升。故实最优 $a=2b$ 或 $y=4/9$，恰有 Jordan 瞬态。另两条非共振线和全部搜索网格见 [phase.py](wave/phase.py)。有限视窗策略在 1,300 个复导纳上最小化
$$
 \rho(T_y)+.065\log\max_{0\le j\le48}\|T_y^j\|_2 .
$$
这里 $T_y$ 是 CIE，$Q$ 和 $\chi$ 是给定的前向参数。$Q=500,\chi=10$ 从纯半径选择换到 $0.6+0.5i$ 时，峰值 3.78265 变为 1.35102，48 步范数 1.00793 变为 0.03283，半径则从 0.92789 微升至 0.92849。最窄半宽从 0.201 反降至 0.04840。它只在这组候选与窗口内最优，不能推成多模连续全局解。

## 4　复移位波变量与实际微弱负耗散

设 $Z=P+i\Gamma$ 是局部对角移位，$P$ 实，$\Gamma>0$，与 $X$ 对易。等价的复参数为 $\gamma=\Gamma-iP$，即 $Z=i\gamma$。定义
$$
 K=G_v+Z,\quad L=I+Z^*X,\quad V=\Gamma^{-1/2}K,\qquad
 U_w=\Gamma^{-1/2}(G_v+Z^*)K^{-1}\Gamma^{1/2},\quad
 S=\Gamma^{-1/2}(I+ZX)L^{-1}\Gamma^{1/2}.
$$
本节 $V$ 与上节的 Krylov 基无关。定义 $\psi=VJ$。对角实正 $\gamma$ 时 $S$ 正是材料 Cayley 反射率。设 $\operatorname{Im}X\succeq0$，则 $L$ 可逆，因为 $-1/\overline{z_j}$ 位于下半平面。$\operatorname{Im}G_v\succeq-\epsilon I$、$\gamma_0=\lambda_{\min}(\Gamma)>\epsilon$ 时 $K$ 也可逆。PR 的线性部分为 $SU_w$，DR 是 PR 与恒等各半。令
$$
 D_w=\tfrac12(I-SU_w)=i\Gamma^{1/2}L^{-1}A_vK^{-1}\Gamma^{1/2},\qquad
 b_w=i\Gamma^{1/2}L^{-1}F .
$$
右边等式用 $LK-(I+ZX)(G_v+Z^*)=2i\Gamma A_v$ 得到。因此
$$
 \psi^+=\psi+b_w-D_w\psi,\quad
 J^+=J+M_v(F-A_vJ),\qquad M_v=iK^{-1}\Gamma L^{-1}.
$$
PR 把同一步长倍增。材料调节采用 $z_j=(0.20+i)/\sqrt{1+x_j}$，减小强对比区域的虚移位并保留实移位。这是可证等价的启发式选取，不假定它最优。

**定理 2（能量与数值域）。** 置 $\eta=\epsilon/\gamma_0<1$，$\delta=4\eta/(1-\eta)^2$，$\sigma=\sigma_{\min}(D_w)$，$T=I-D_w$。则
$$
 \|S\|\le1,\quad \|U_w\|^2\le 1+\delta,\quad
 \operatorname{Re}\langle v,D_wv\rangle\ge\|D_wv\|^2-\tfrac14\delta\|v\|^2,
 \quad
 \rho(T)^2\le\|T\|^2\le 1-\sigma^2+\delta/2 .
$$
特别地，无源且原解唯一时 $\sigma>0$，DR 严格收缩。无源但奇异时，若方程相容，DR 在固定点集合之外满足
$\|T v\|^2\le\|v\|^2-\|D_wv\|^2$。轨道相对任一固定点 Fejér 单调，增量平方可和，有界轨道的某收敛子列极限是固定点。取该点为距离中心，单调性使全序列收敛。PR 非扩张本身不足以推出迭代收敛，例如 $G=0,X=0$ 时 PR 的波线性部分为 $-I$。

**证明。** 两个波 $a=\Gamma^{-1/2}(E+ZJ)$、$b=\Gamma^{-1/2}(E+Z^*J)$ 满足
$\|a\|^2-\|b\|^2=4\operatorname{Im}(J^*E)$。材料支路 $J=XE$ 时 $a=Sb$，右边非正。环境支路 $E=G_vJ$ 时 $b=U_wa$，右边至少为 $-4\epsilon\|J\|^2$。由 $\operatorname{Im}[\Gamma^{-1/2}K\Gamma^{-1/2}]\succeq(1-\eta)I$ 得 $\|J\|\le\|a\|/[\sqrt{\gamma_0}(1-\eta)]$。代入即得两支路界。展开 $(I-2D_w)^*(I-2D_w)\preceq(1+\delta)I$，再展开 $T^*T$ 即得余式。

**直接计算的更紧证据。** 只用 $\min\operatorname{Im}G_v$ 可能给出空泛界。定义
$$
 \nu=\lambda_{\min}[(D_w+D_w^*)/2],\quad
 g=\lambda_{\min}(D_w+D_w^*-D_w^*D_w).
$$
则数值域在 $\operatorname{Re}z\ge\nu$，且 $\|T\|=\sqrt{1-g}$。不必要求 $SU_w$ 已经非扩张。原 3 GHz 四个支撑算子的最小耗散约为 −0.01072 至 −0.01006。L4 实测单位移位的 $g$ 为 0.00817 至 0.01216，材料调节后为 0.01903 至 0.02673。两个波坐标的 $\nu$ 也全为正。[逐组记录](results/aa.csv)来自双精度 Hermitian 特征值，属数值证据，未作区间算术认证。严格反例为一维 $X=1,G=1-i\epsilon,Z=i$，其中 $0<\epsilon<1$ 可任意小，此时 $A=i\epsilon$ 可逆但 $D_w=-\epsilon/(2-\epsilon-i\epsilon)$，故 $|T|>1$。

## 5　带保护的 Anderson–Port-DR 与块残差最小化

用 Frobenius 内积。$\mathcal R(\psi)=b_w-D_w\psi$。以当前列块为基，在最近 $m$ 个差块中解
$$
 \min_H \|\mathcal R_k-\Delta\mathcal R H\|_F^2+\lambda_k\|H\|_F^2,\quad
 \bar\psi=\psi_k-\Delta\psi H,\quad
 \bar R=\mathcal R_k-\Delta\mathcal R H .
$$
$H$ 是复矩阵，允许右端间混合。$\lambda_k$ 是残差差 Gram 平均对角的 $10^{-12}$ 倍。$H=0$ 可行，故 $\|\bar R\|\le\|R_k\|$。精度异常则退回 $H=0$。尝试 II 型 Anderson 步 $\bar\psi+\bar R$。若实残差不超过 $\xi\|\bar R\|$，$\xi=.999$，即接受。否则对 $D_w\bar R$ 作一次最小残差标量步。若仍不达该比例，沿 $D_w^*\bar R$ 做精确标量线搜索。复标量的最优系数为 $\langle D_w Z,\bar R\rangle/\|D_w Z\|_F^2$，内积对第一项共轭，$Z$ 表示该候选方向。零残差直接退出。

**定理 3（有限记忆可任意）。** 只要 $D_w$ 可逆，精确算术中上述保护算法每轮有
$$
 \|R_{k+1}\|_F\le
 \max\{\xi,\sqrt{1-\sigma_{\min}(D_w)^2/\|D_w\|_2^2}\}\,\|R_k\|_F.
$$
这是含微弱负耗散或更大非无源误差时的保底界，前提是变换有定义且原问题唯一。方向 $Z=D_w^*\bar R$ 的最优平方下降为 $\|D_w^*\bar R\|_F^4/\|D_wD_w^*\bar R\|_F^2\ge\sigma_{\min}(D_w)^2\|\bar R\|_F^2/\|D_w\|^2$，另两条路径有显式验收界，故结论成立。波残差收敛蕴含 $J$ 收敛，若极限 $T_p$ 可逆，还原开路解同样收敛。数值上还须复核原方程，不能把较小波残差直接当作目标误差。

若 $\nu>0$，则在 $\bar R$ 方向的标量最小化已保证因子 $\sqrt{1-\nu^2/\|D_w\|^2}$。波空间 GMRES 第 $k$ 阶包含各次标量步的多项式，故也满足这一因子的 $k$ 次幂。类似的数值域方法见 [Liesen 与 Tichý](https://arxiv.org/abs/1211.5969)。无重启、满精度且正确处理秩亏时，可逆矩阵的 Krylov 解在最小多项式次数内终止，不能把次数简单除以右端数。例如所有右端相同只提供一个方向。

[accelerate.py](wave/accelerate.py) 还测试电流空间的另一种块 GCR。将 $M_vR_k$ 的像 $A_vM_vR_k$ 对已有正交像块作两遍投影，同时对原方向作相同系数的消元，保留独立新列。若累积方向为 $P$、$A_vP=Q$ 且 $Q^*Q=I$，则 $J=J_0+P Q^*R_0$ 是该方向空间的最小残差解。若每轮完整生成对应块空间，则与该空间的块 GMRES 具有相同最小值。截断、缺秩、停滞与度量选择均须分别检查。此实现与 [anderson.py](wave/anderson.py) 的 II 型步分开报告。[Walker 与 Ni](https://doi.org/10.1137/10078356X) 的线性全历史关系及 [Potra 与 Engler](https://arxiv.org/abs/1102.0796) 的停滞条件，均不构成有限记忆无保护算法的普适保证。

## 6　能进入材料法方程的软波缺陷

硬接收投影 $P_0$ 若满足 $CP_0=0$，则 $(G_v-G)P_0=0$。只把 $G$ 的名字换成 $G_v$ 不会沿该方向施加反馈。下列方案允许接收残差存在，物理读出统一回到原方程。

**多码开放体。** 用 $CV=I$ 的右逆，取 $J_v=J_{v,\rm phys}+Vq$。波缺陷的线性部分正比于 $L^{-1}(I-XG_v)Vq$。其中 $G_vV=GV-BU$，同时有非零物理读出。设物理开路增量为 $D=Z_{\rm target}-Z_0$，则 $\delta D=(I+DU)q(I+UD)$，再经互易对称化、阻抗至波变换和每个真实码的导数得到 $M q$。该导数由对 $D=D_v(I-UD_v)^{-1}$ 求微分直接验证，转置均为互易转置。把两个索引按行展开后有
$$
 \min_q \|e+J_x d+M\,\mathrm{vec}_r(q)\|^2
  +\tau^{-1}\operatorname{tr}(q^* Q q)
 =\|e+J_xd\|_{[I+\tau M(Q^{-1}\otimes I)M^*]^{-1}}^2 .
$$
$Q$ 为归一化波缺陷 Gram 加正岭。取 $q$ 的正规方程代回并用 Woodbury 即证。按行向量右乘 $Q^{-1}\otimes I$ 时，把系数行还原成矩阵要**左乘 $Q^{-T}$**。这一点影响了开放体开发第一版，[差分与增广系统校验](synthetic/verify_lift.json)支持修正版。$\tau=0$ 的极限是精确物理切线。正 $\tau$ 时反馈可改变步子，若残差或有效导数落在空空间里仍可能不变。

**实测。** 缺行接收矩阵 $H$ 随源改变。以反标定复数据形成 $e=HJ-y$，令 $G_v=G-idH^TH$、$E_v=E-idH^Te$、$q=1+c\chi$，其中 $c=-i\gamma$ 或 $\beta$。消去全部软电流后的材料步目标为
$$
 \|e+D_\star d_x\|^2_{[BB^*+\lambda^{-1}R\operatorname{diag}(|q|^2)R^*]^{-1}},
\quad R=H(I-XG)^{-1},\quad B=I+R(idXH^T).
$$
$D_\star$ 内的总场须改为 $E-idH^Te/q$，否则缺失波坐标的材料导数。逐源只需小接收矩阵。这里的反馈是数值构造，不能由 $d>0$ 推出有源复接收核的耗散性。见[完整推导和单位约定](fresnel/THEORY_ZH.md)。

**软块的收敛边界。** 对固定线性化，设白化后的实增广系统为 $Lz-b$，$z=(d_x,\operatorname{Re}q,\operatorname{Im}q)$，加入正岭后 $H=L^TL\succ0$，$d_x$ 有盒约束。固定 $0<a<2/\lambda_{\max}(H)$，则投影步 $\Pi(z-aL^T(Lz-b))$ 的 Lipschitz 常数不超过 $\max_j|1-a\lambda_j(H)|<1$。这是由欧氏投影非扩张和实对称谱分解得到的。也可先消去 $q$，Schur 补同样正定。这里直接消元。若用两块精确交替求解，每块下降至少为其最小块特征值乘步长平方再除二，目标有下界，步长趋零，强凸给出有界水平集。任意聚点由各块最优性和闭图性满足联合 KKT，唯一性使全序列收敛。该结论限一次冻结切线，外部重线性化、非凸形状先验与时限选点不受此全局保证。

### 冻结 Cayley 软波子问题的松弛 ADMM

**定理 3 的补充（材料盒的反射分裂）。** 将软波变量精确消元，实增广白化后，令 $A=J^TWJ+R+\mu I$，其中 $W\succ0$ 为上面的 Schur 权，$R\succeq0$ 表示正则，$\mu>0$。若表示复导数，先按实部与虚部堆叠。取任意正对角 $D$，$d_x=Du$。置 $B=DAD$、$a=Dg$、$\mathcal B=\{u:0\le x+Du\le12\}$。考虑
$$
 \min_{u=z}\left(\tfrac12 u^TBu+a^Tu\right)+\iota_{\mathcal B}(z),
 \qquad mI\preceq B\preceq LI,\quad m>0 .
$$
无论环境是否严格无源，只要所需逆存在且 Schur 消元合法，此假设成立，例如 $m=\mu\min_i D_{ii}^2$ 可用。对偶按罚系数 $\lambda>0$ 缩放为 $s$，松弛系数 $0<\alpha\le2$。迭代采用
$$
 y=(B+\lambda I)^{-1}[\lambda(z-s)-a],\qquad
 w^+=\alpha y+(1-\alpha)z+s,\qquad
 z^+=\Pi_{\mathcal B}w^+,\quad s^+=w^+-z^+ .
$$
置 $P(v)=(B+\lambda I)^{-1}(\lambda v-a)$。从第二步起 $z=\Pi_{\mathcal B}w,\ s=w-z$，代入得
$$
 w^+=(1-\alpha/2)w+(\alpha/2)(2P-I)(2\Pi_{\mathcal B}-I)w .
$$
盒反射逐坐标为连续折线，斜率绝对值一，因而非扩张。二次项的仿射反射线性部分为 $(\lambda I-B)(\lambda I+B)^{-1}$，算子范数
$$
 \delta=\max_{t=m,L}\frac{|\lambda-t|}{\lambda+t}<1 .
$$
故全局 Lipschitz 因子至多 $1-\alpha(1-\delta)/2$。Banach 给出唯一固定点，固定点处有 $y=z$、$Bz+a+\lambda s=0$ 与 $s\in N_{\mathcal B}(z)$，恰为 KKT。反向也成立。任何固定活动面上的导数 $J_w$ 均满足
$$
 \operatorname{spec}(J_w)\subset W(J_w)
 \subset\{z:|z-(1-\alpha/2)|\le\alpha\delta/2\}.
$$
分段边界的广义导数也满足此界，因为范数球凸。平衡两端得最小上界的 $\lambda=\sqrt{mL}$，$\delta=(\sqrt{L/m}-1)/(\sqrt{L/m}+1)$。高条件数会使该界逼近一。若去掉正定条件，例如 $B=0$ 且盒内梯度为零，则每个内点都是固定点，不能声称严格收缩。

[体素实现](synthetic/projected.py)取 $D_{ii}=\max(A_{ii},10^{-8})^{-1/2}$、$\lambda=0.10$、$\alpha=1.6$，做 56 步后再与可行的对角投影下降步择优。有限步不保证达到最优。该证明不要求对整个波核做正定修补，适用于带微弱负耗散的离散核，但退化的变换、未正则化的奇异问题、非线性外层重启与非凸字典均超出范围。

## 7　对观测和预测同时耗散的闭腔反演

### 7.1　物理与等价变换

令 $\Phi$ 为 PEC 空腔电场的实正交解析模态，$E_x$ 取 $\cos k_xx\,\sin k_yy\,\sin k_zz$，其他分量循环，横向极化与波矢正交，纵向沿波矢。三角函数以腔体坐标为自变量，按体积归一。使用 20 横模和 6 纵模，前 16 个横模可直驱，另有不可直驱模态。$P$ 为前 16 模的等距嵌入，$f$ 用 GHz，
$$
 V(x)=\Phi^T\operatorname{diag}(x)\Phi,\quad
 A(x)=\Lambda/f^2-(1+i/Q)I-(1+0.002i\,3/f)V(x).
$$
$\Lambda$ 为横向本征频率平方，纵向为零。$V$ 由网格积分得到，系数含三分量。此模型严格求解截断弱形式，未证明对无限模态 Maxwell 收敛。空腔 $Q$ 表示壁损参数，加载后的线宽还含端口与材料。实串阻 $r=.003$，幅耦合 $w=.10$，
$$
 Z_p=rI-iw^2P^TA^{-1}P,\quad
 T_h(x)=P^T[A(x)-ihPP^T]^{-1}P,\quad h=w^2y/(1+ry).
$$
物理端口 $y=1$，$h_0=w^2/(1+r)$。直接代入 $S=I-2(I+Z_p)^{-1}$ 并用矩阵求逆引理给出
$$
 S=\frac{r-1}{r+1}I-\frac{2iw^2}{(r+1)^2}T_{h_0},\qquad
 T_h=\mathcal D_\Delta(T_{h_0})=(I-i\Delta T_{h_0})^{-1}T_{h_0},\quad \Delta=h-h_0.
$$
实 $h<w^2/r$ 只需 $y=h/(w^2-rh)$。数值上的最大 $h=2.55$ 对应 $y=1085.1$，它并不要求硬件实现这一极端导纳。对有噪全端口数据先按互易性对称化，作同一仿射校准，再对**两边**同时施加 $\mathcal D_\Delta$。数据仍来自 16 个真实驱动，未调用测试频点、探针或材料标签。物理 $S$ 误差始终由 $h_0$ 独立复核。

**定理 4（数据变换是双侧加权）。** 对 $U,V$ 满足相关逆存在，
$$
 \mathcal D_\Delta(U)-\mathcal D_\Delta(V)
 =(I-i\Delta U)^{-1}(U-V)(I-i\Delta V)^{-1}.
$$
左右消去分母即证。$\mathcal D_{\Delta_1}\mathcal D_{\Delta_2}=\mathcal D_{\Delta_1+\Delta_2}$，故可逆。若 $\operatorname{Im}U,\operatorname{Im}V\succeq0$、$\Delta\ge0$，两个因子范数至多 1，因为其逆的实部至少为 $I$。若端点有负耗散缺口 $\epsilon$，各因子界改为 $(1-\Delta\epsilon)^{-1}$，要求分母正。对 $T_h$，由 $-\operatorname{Im}A\succeq Q^{-1}I$ 即得无源性。

这等价于把对波的残差改成随当前材料及测量变化的双侧软权。微分正是两个同点因子夹住原导数。在精确数据点，若完全推送噪声协方差并逐点精确白化，可逆线性变换不改变局部 Fisher 信息。这里有意在中途使用虚拟坐标的欧氏度量，最后回到物理坐标。该机制改变非线性路径，不创造信息。有关阻抗边界数据和复频减振的不同研究背景见 [Isaev 与 Novikov](https://arxiv.org/abs/1204.0076) 及 [Shin 与 Cha](https://academic.oup.com/gji/article/177/3/1067/625063)。此处的 $h$ 只改变有限端口项，未改变传播频率或体吸收。

### 7.2　为什么端口耗散能改变跳周区

**定理 5（可观测子空间的切线锥条件）。** 设真材参照 $x_*$ 在同一材料盒内，$D=x_*-x$，$d=Q^{-1}$。按直驱 o 与未直驱 u 分块，对内部块取 Schur 补
$$
 L(x)=A_{oo}-A_{ou}A_{uu}^{-1}A_{uo},\quad
 T=(L(x)-ihI)^{-1},\quad T_*=(L(x_*)-ihI)^{-1}.
$$
$A_{uu}$ 可逆。对任意 $v$，令 $z=(v,-A_{uu}^{-1}A_{uo}v)$，则 $v^*Lv=z^*Az$，故 $-\operatorname{Im} L\succeq dI$，$\|T\|\le(d+h)^{-1}$。令 $B=L(x)-L(x_*)$，$B_1=-L'(x)[D]$，$E=T_*-T$。由 $E=TBT_*$、$T'[D]=TB_1T$ 得
$$
 \boxed{E-T'[D]=TB E+T(B-B_1)T}.
$$
对于 $E\ne0$ 有
$$
 \eta=\frac{\|E-T'[D]\|_F}{\|E\|_F}
 \le\frac{\|B\|_2}{d+h}+
 \frac{\|B-B_1\|_F}{(d+h)^2\|E\|_F}.
$$
多频情况下取第一项的最大值，第二项的矩阵用逐频堆叠 Frobenius 范数。若只有可见模且 $A$ 对材料仿射，第二项为零。在有界材料盒上，若 $d+h$ 严格超过任意两材料间的 $\|B\|_2$ 上界且观测映射单射，则无噪数据拟合没有另一个盒内一阶驻点。有限可用导纳未必达得到这一界。存在隐模时第二项反映自能对内部材料的非线性，不能仅从直驱线宽推出全局结论。

**带噪证明。** 令实测虚拟数据 $T_*+N$，$\nu=\|N\|_F/\|E\|_F$，$f=\frac12\|T-T_*-N\|_F^2$。实内积 Cauchy 不等式给出
$$
 -f'(x)[D]=\operatorname{Re}\langle E+N,T'[D]\rangle
 \ge[1-\eta-\nu(1+\eta)]\|E\|_F^2.
$$
若括号严格正，朝向真材的盒内线段是下降方向，故不可能是约束驻点。这证明上段结论，也解释为何有噪声时只在分辨极限之外适用。正则目标还要扣除正则导数。若 $E=0$ 且有非唯一材料，数据本身不能排除该点。$\eta$ 超过一只说明充分条件失效，不能反推梯度一定反向。

**局部非线性不动点。** 在实参数上把复残差堆叠成实向量。设光滑残差在内点 $x_*$ 为零，$J_*=DT_h(x_*)$ 满列秩，LM 参数 $\mu>0$ 固定。映射 $x\mapsto x-(J^TJ+\mu I)^{-1}J^Tr$ 在该点的导数为 $\mu(J_*^TJ_*+\mu I)^{-1}$，因为含残差本身的乘积项均为零。谱范数为 $\mu/(\sigma_{\min}^2(J_*)+\mu)<1$。连续性给出充分小邻域内的 Banach 收缩，附加盒投影在固定点不动时仍非扩张。若非零残差的一阶点满足 $J^Tr=0$，在同点导数中多出 $-(J^TJ+\mu I)^{-1}\sum_i r_i\nabla^2r_i$。例如 $\|\sum_i r_i\nabla^2r_i\|<\sigma_{\min}^2(J)$ 仍足够。真实三维问题可能秩亏、有盒边界、可变阻尼和模型差，不能据此声称所有反演收敛。

[离线诊断](cavity/MECHANISM_ZH.md)将 $x_*$ 固定为真材体积投影，分别在相同起点、相同频率比较两个 $h$。$N$ 包含热噪声与网格误差。线上不知 $D$、$\eta$、$\nu$，这些量不能作为选点规则。

### 7.3　模态 CIE 的强对照

令 $G$ 为匹配空腔模态逆，$F_0=GP$，$X=\alpha V(x)$，$F=F_0+GJ$。由 $T=P^TF$ 硬锁前 16 行 $J_o$，因为这里 $G$ 在空腔模态上对角。对其余行，给定材料精确最小化
$$
 \|r\|^2=\|(I+\beta V)^{-1}[J-X(F_0+GJ)]\|_F^2 .
$$
对隐藏列用 QR 得正交投影 $\Pi$，取残差的投影切线
$-(I-\Pi)(I+\beta V)^{-1}\delta V(\alpha F+\beta r)$。其余随最优隐藏电流变化的项在 $\Pi$ 内，与 $r$ 正交，故所得梯度精确，二次度量是投影 Gauss–Newton 近似。[cie.py](cavity/cie.py)检验方向导数和精确材料零缺陷。开放三维的 FFT-CIE-I 仍用原 Fourier 辅助表示和两阶段日程。

## 8　迁移与再检验所需的导数

### 8.1　四个可见主动口

对每一码的主动选择阵 $P_a$、主动端置零的反射系数对角阵 $\Gamma_k$，入射传递为 $W_k=(I-\Gamma_k S)^{-1}P_a$。主动响应 $S_k=P_a^TSW_k$，故互易下 $\delta S_k=W_k^T\delta S W_k$。在闭腔有限模态系统中先对模态端口做已知实正交混合 $O$，只对每码 $S_k$ 作第 7 节的仿射校准和 $\mathcal D_\Delta$。切线的两支场均右乘 $O W_k(I-i\Delta T_k)^{-1}$。将全部被动终端逐个换成 $y_j=(1-\Gamma_j)/(1+\Gamma_j)$，独立解原模态系统得到同一加载响应。[coded_model.py](cavity/coded_model.py) 核对两种做法与有限差分。$h$ 只作用于实际激活的四维子空间，式中绝无从四维观测恢复未见全矩阵的步骤。未驱动方向产生的 Schur 余项可以变大。

### 8.2　模态空间的软波消元

对 $A_h=A-ihPP^T$、$F=A_h^{-1}P$，令 $X=\alpha V$、$L=I-i\gamma X$、$C=F^TL$、$E=T_h-T_h^{obs}$。加入软状态误差 $q$，使内部场为 $F-A_h^{-1}Lq$。对应的目标
$$
 \min_q\|E-Cq\|_F^2+\tau^{-1}\|q\|_F^2
 =\|\Sigma^{-1/2}E\|_F^2,\quad
 \Sigma=I+\tau CC^*,\quad q_*=\tau C^*\Sigma^{-1}E .
$$
推导同第 6 节。对材料的总微分，固定最优 $q_*$ 时
$$
 \delta E-\delta C q_* = F^T\delta X
 [F-A_h^{-1}Lq_*+i\gamma q_*].
$$
因 $q_*$ 的一阶条件，显含 $\delta q_*$ 的项对目标梯度相消。以 $\Sigma^{-1/2}$ 左乘方括号对应的导数，所得梯度是精确约化梯度，法矩阵为投影 GN 近似。模态 Gauss–Newton 实验以 Cholesky 左白化，$\gamma=.5$。$\tau\downarrow0$ 时回到虚拟参考的物理解，$h=h_0$ 时再回到真实输出。两个开关的互相作用必须在相同模态截止和材料空间检验，见 [order.py](cavity/order.py)。12³ 对照用同一消元的伴随梯度与 L-BFGS-B，不显式构造法矩阵，见 [replication_fit.py](cavity/replication_fit.py)。

### 8.3　截断造成的信息上限

若只有 $K$ 个实基函数，固定的无色散空间对比度只通过 $V(x)=\sum_j x_j V_j$ 进入，上三角实自由度不超过 $K(K+1)/2$。无论选择多少频率、端口与负载，沿 $\sum_jd_jV_j=0$ 的扰动保持整个模型完全相同。$K=26$ 时上限是 351，12³ 材料的零空间维数至少为 1,377。取非零核向量 $d$，以 $\|d\|_\infty=1$ 归一化，$x_\pm=5.5(1\pm d)$ 使每个体素落在 $[0,11]$。两份材料的激励、端口和未见频率响应完全相同。频率相关的已知复标量 $\alpha(f)$ 不改变这一点。此为**材料矩映射**的不可见性，区别于第 3 节单个场模的端口解耦。增加材料网格、改用 Anderson 或加大阻尼均不能消除此核。

## 9　每次只有四个主动口时，如何恢复统一参考

下述结果只要求线性、互易以及明确的共同参考。用少端口 VNA 及非理想终端恢复多端口参数已有文献，例如 [Rolfes 与 Schiek](https://doi.org/10.5194/ars-5-439-2007) 和 [Kam 与 Kim](https://doi.org/10.1109/LMWC.2007.903467)。这里检验的具体组合是端口对覆盖、可逆统一参考拼接及其后用于强非线性材料步的全维耗散。不能将网络参数换参考本身列作新发明。

**一般的符号不定性。** 任意对角反射码 $\Gamma_k$ 与对角符号矩阵 $D$ 交换。在每个主动组上，若 $DP_k=s_kP_k$、$s_k=\pm1$，则
$$
 P_k^T D S D(I-\Gamma_k D S D)^{-1}P_k
 =s_k^2 P_k^T S(I-\Gamma_k S)^{-1}P_k .
$$
把同码出现的一对主动口连边，$D$ 可在每个连通分量独立选符号。固定 4+12 有至多 12 个额外独立符号，四组互不重叠的轮换仍有 3 个，综合每码的精确反射值也不能破除这一对称性。它是任意互易网络的规范不定性，几何模型和空场锚可能排除部分分支。不能将其直接断言为材料非唯一。

**定理 6（共同参考下的充分必要覆盖条件）。** 令 $S$ 为匹配网络，统一端接反射系数 $\gamma$ 已知，$|\gamma|<1$，每次只把主动集合的终端撤下。在 $M$ 端口、$p$ 主动端口、任意互易严格收缩的网络类中，以无噪主动子块恢复完整网络，充要条件是每对端口都被同一主动集合包含，且所有对角项可见。对 $p\ge2$，至少需 $\lceil M(M-1)/[p(p-1)]\rceil$ 个时隙。这是**统一端接与无其他结构先验**下的界。

**证明。** 记 $Y_k$ 为已端接其余口时主动响应，$T=S(I-\gamma S)^{-1}$。再在主动口补上相同终端，闭合反馈得到
$$
 Y_k(I-\gamma Y_k)^{-1}=P_k^T T P_k .
$$
直接由 $b=Sa$、$a=P_k u+\gamma b$ 消去非主动波也可验证。测到全部条目便可逐项拼接 $T$，然后 $S=T(I+\gamma T)^{-1}$。若少了 $ij$ 条目，取 $T=0$ 与 $T=\epsilon(e_ie_j^T+e_je_i^T)$。缺少对角时只加相应秩一项。充分小的实 $\epsilon$ 产生另一个严格无源互易 $S$，其所有可见子块完全相同。最后每个时隙至多覆盖 $p(p-1)/2$ 个不同无序对，计数即得下界。

**达到界的四口接法。** 以 $\mathbb F_4=\mathbb F_2[a]/(a^2+a+1)$ 标记 16 个点 $(x,y)$。主动组为 4 条竖线和 16 条 $y=mx+b$。横坐标相同的任意两点共一条竖线，否则唯一确定斜率与截距，故 20 条线上每一对恰出现一次。24 时隙时重复一个平行类，将相同条目作等权平均。每个端口共主动 6 次。用固定正交混合 $O$ 时先恢复设备网络再换回模态坐标。逐码四维变换和全维变换对照使用完全相同的原始波。它要求每个端口都能在不同时隙成为主动口。固定四口接线不能用后处理补齐这些条目。

**噪声。** 对 $B(X)=X(I-\gamma X)^{-1}$ 有
$$
 B(\hat X)-B(X)=(I-\gamma\hat X)^{-1}(\hat X-X)(I-\gamma X)^{-1}.
$$
若 $\|X\|\le1$、$\|\hat X-X\|\le e$ 且 $|\gamma|(1+e)<1$，则 Frobenius 放大因子不超过 $[(1-|\gamma|)(1-|\gamma|(1+e))]^{-1}$。重复项的平均使拼接误差平方不超过各块误差平方和。全局逆变换的右因子 $(I+\gamma T)^{-1}=I-\gamma S$ 范数至多 $1+|\gamma|$，若 $\|\hat T-T\|\le d$ 且 $|\gamma|(1+|\gamma|)d<1$，双侧放大界为 $(1+|\gamma|)^2/[1-|\gamma|(1+|\gamma|)d]$。因此无噪精确不意味着有噪方差相同。正式选择完全按原时隙的物理复波。

## 10　材料可以混合亮暗模时，任何被动端口仍不能救回的频带

第 3 节的不变特征向量假设对非均匀介质很强。下面用两条迹恒等式替换它。结论是**即使材料把暗场旋向端口，只要保留足够大的暗场材料矩，整个 Born 或移位 CIE 的谱半径仍被统一地挡在 1 以上**。单个迭代特征值此时通常会随负载移动。

### 定理 7　被动反馈下的一阶和二阶迹下界

设 $n$ 维空腔格林矩阵有分解
$$
 G=gP+G_\perp,\qquad P=P^*=P^2,\quad PG_\perp=G_\perp P=0,\qquad
 g=(f_0^2/f^2-1-i/Q)^{-1},\quad
 \operatorname{Im}G_\perp\succeq Q^{-1}G_\perp^*G_\perp.
$$
$P$ 投影到某个子空间，端口不能直接加载它。无需假设 $P$ 与材料矩 $V\succeq0$ 对易。设 $\alpha=1+i\ell,\ \ell\ge0$，$R=V(I+\beta V)^{-1}$，$\beta\ge0$ 为**实材料**移位，第 1 节对应的电流迭代矩阵为 $T=R(\alpha G+\beta I)$。定义
$$
 \beta/\alpha=p-i\eta,\qquad r=\|R\|_2,\quad W=PRP,\quad
 a=(\operatorname{Im}g)\operatorname{tr} W,\quad
 b=(\operatorname{Im}g)\|W\|_2,\qquad
 t=\rho(T)/|\alpha|.
$$
则同时有
$$
 \boxed{E=nt+\eta\,\operatorname{tr}R-a\ \ge0,}
$$
$$
 \boxed{(b-\eta r)_+^2\ \le\
 nt^2+\left(\sqrt{QrE}+|\operatorname{Re}g|\,\|W\|_F+p\|R\|_F\right)^2.}
$$
在 $E\ge0$ 的区间右边单调不减，因此可先由第一式给出下界，再用第二式二分提高。二者对每一个满足耗散不等式的外部终端同时成立，包括非对角和随频率改变的终端。

**证明。** 由矩阵乘积谱恒等式，$T/\alpha$ 与
$$
 Z=R^{1/2}(G+(p-i\eta)I)R^{1/2}=A+iB,\qquad A=A^*,\quad B=B^*
$$
有相同代数谱，允许 $R$ 奇异。记 $D=R^{1/2}G_\perp R^{1/2}$。由 $\operatorname{tr} B\le nt$ 得
$$
 0\le\operatorname{tr}\operatorname{Im}D\le E,\qquad
 \|D\|_F^2\le r\operatorname{tr}(R G_\perp^*G_\perp)\le QrE.
$$
$R^{1/2}PR^{1/2}$ 与 $PRP$ 的非零谱相同。因此 $\|B\|_F\ge(b-\eta r)_+$，而 $\|A\|_F$ 不超过第二式圆括号内的数。最后利用
$$
 -nt^2\le\operatorname{Re}\operatorname{tr} Z^2
 =\|A\|_F^2-\|B\|_F^2.
$$
移项即得结论。整个论证没有把非正规矩阵的范数当作其谱半径。证毕。

**物理适用条件。** 在第 7 节的 PEC 中，若 $P$ 是未直驱空腔模的投影，耗散反馈只作用于它的正交补。对任意端口导纳矩阵 $Y$ 满足 $\operatorname{Re}Y\succeq0$，写 $U=Y(I+r_sY)^{-1}$，串阻记为 $r_s>0$。两边用 $I+r_sY$ 做合同变换得 $\operatorname{Re}Y+r_sY^*Y\succeq0$，故 $\operatorname{Re}U\succeq0$。在补空间内，空腔算子加上 $-iw^2 P_o U P_o^*$ 后仍有 $-\operatorname{Im}A_\perp\succeq Q^{-1}I$。与 $G_\perp=A_\perp^{-1}$ 作合同变换即得假设。这里 $P_o$ 是驱动的嵌入矩阵。反馈改变内部基函数或引入新的端口方向时，需重新验证这个分解。

### 推论　九件材料共同失效的连续区间

在 26 模系统第 17 个模上取秩一 $P=ee^T$。它与第 16 模同频，波数指标为 $(1,1,2)$，且仅前 16 个模可直驱。$f_0^2=\tfrac94(1+(25/27)^2+(100/47)^2)$，单位 GHz²。对 $Q=500$、$\ell=.006/f$ 和九件 24³ 的**存档实对称材料矩**，有下述严格结论
$$
 \boxed{3.78970\le f\le3.79044\ {\rm GHz},\quad 0\le\beta\le6
 \quad\Longrightarrow\quad \rho(T)>1.01.}
$$
这是所有合格被动负载、所有实移位和连续频率上的结论。它不适用于复移位、波 DR、Krylov 求解或改变频率的非线性反演。稳定的特殊右端仍可能不激发不稳定模。

**可复核的有理数证明。** 存档双精度数分别视为精确二进有理数，$V$ 取原始两三角的算术平均。取 $u=1/10$。在上述区间内 $Q|f_0^2/f^2-1|\le u$，故 $\operatorname{Im}g\ge Q/(1+u^2)$，$|\operatorname{Re}g|\le u\operatorname{Im}g$，$\ell\le.0016$。假设 $\rho\le1.01$，则 $t\le1.01$、$\eta r\le.0016$，且 $a\le K=26(1.01+.0016)$。因为 $P$ 是秩一，$b=a$，$|\operatorname{Re}g|\,\|W\|_F\le uK$。还有 $p\|R\|_F\le\sqrt{26}<5.10$。

$R$ 随 $\beta$ 按半正定序递减。在下表每个闭区间 $[l,h]$ 的右端 $h$，用正定性逐件核对 $e^T R_h e>w_0$。具体检验 $V\succ0$ 和
$$
 \begin{bmatrix}I+hV&e\\e^T&1-h w_0\end{bmatrix}\succ0.
$$
后一式取 Schur 补即得所需下界。令 $a_0=Q w_0/(1+u^2)$。若 $a_0>K$，第一式已矛盾。否则用 $r\le1/l$，第二式要求
$$
 (a_0-.0016)^2\ \le\ 26(1.01)^2+
 \left(\sqrt{Q(K-a_0)/l}+uK+5.10\right)^2 .
$$
最后三行均严格违反此式。移项后先核对正号再平方，比较只需整数乘加。使用的四行参数如下。

|实移位闭区间|统一 $w_0$|排除依据|
|---|---:|---|
|0 至 4.5|0.0544|迹|
|4.5 至 5.5|0.0498|迹与平方迹|
|5.5 至 5.75|0.0487|迹与平方迹|
|5.75 至 6|0.04784|迹与平方迹|

[一条命令核算](cavity/no_load.py)读取[九份材料矩](cavity/evidence/moments.npz)，以整数无分数消元检验全部顺序主子式，并输出[36 条严格正余量](cavity/evidence/exact_floor.csv)。这里的整数余量只证符号，不直接代表谱间隔。程序同时核对精确 $f_0^2$ 和代码保存的浮点本征值。证明以存档离散材料矩为输入，未对连续材料、模态截断、求积或制造偏差做区间证明。另有按各件浮点量计算的[更宽充分区间](cavity/evidence/intervals.csv)，不与本推论混用。

## 11　材料表示的误差下界和体积上界

设细格材料 $x$ 和粗格估计 $u$ 都是分片常数，$P_m$ 是到 $m^3$ 个等体积格元的体积平均投影。归一化盒上用 $L^2$ 范数。令 $d=\|x-P_mx\|/\|x\|$，假设 $P_mx\ne0$。有严格恒等式
$$
 \frac{\|u-x\|^2}{\|x\|^2}
 =d^2+(1-d^2)\frac{\|u-P_mx\|^2}{\|P_mx\|^2}.
$$
这是因为 $x-P_mx$ 在每个粗单元上积分为零，同时与 $P_mx$ 和 $u-P_mx$ 正交。材料盒允许 $P_mx$ 时，下界 $d$ 可达。对 6³ 与 32³ 这种非嵌套网格，计算两组格子的重叠体积即可，不能简单抽点代替。

给定对比度阈值，把真材先在细网二值化。令 $a_i$ 是各粗格被真材占据的比例，$a_{(i)}$ 按降序排列，$A=\sum_i a_i>0$。粗格估计二值化后的最大 IoU 等于
$$
 \max_{1\le k\le m^3}
 \frac{\sum_{i\le k}a_{(i)}}{A+k-\sum_{i\le k}a_{(i)}}.
$$
固定选中格数 $k$ 时，分式随交集体积严格增加，取前 $k$ 个占据率即可。再对 $k$ 枚举得证。若 $d\ge0.5$ 或最大 IoU 不超过 0.5，当前四项工程门必定失败。两个独立的最优解可能不同，通过这两个必要条件不保证四项联合门可达。

这些结论针对指定细格分片真材的几何误差。波算子通常不保持材料正交性。相同正交分拆在传播后会出现交叉项，不能把投影真材的带外波误差视作下界。[重叠积分实现](cavity/resolution.py)与[第一组 18 件的逐件极限](cavity/evidence/transfer_limits.csv)给出对应数值。
