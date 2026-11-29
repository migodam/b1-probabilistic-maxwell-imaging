# 复 β 下的实材料读出与固定材料传播

采用 $e^{-i\omega t}$ 出射约定。设 $X=\operatorname{diag}(\chi)$ 为非负实标量材料，$E=B+GJ$。本轮检验复 $β$ 是否改变同一离散 TM 方程的传播，以及这种变化能否传到标量 CIE 的交替更新。传播分析固定 $X$，材料读出固定 $J,E$。二者使用不同的优化变量。

## 实盒全局极小值

在单个像素写 $x=\chi_i$。给定非负源权 $w_s$，定义

\[
A=\sum_s w_s|J_s|^2,\qquad B_1=\operatorname{Re}\sum_s w_s\overline{J_s}E_s,\qquad C=\sum_s w_s|E_s|^2,
\quad a=\operatorname{Re}\beta,\quad c=|\beta|^2.
\]

固定 $J,E,\beta$ 的目标和实导数为

\[
f(x)=\frac{c}{2}\frac{A-2B_1x+Cx^2}{1+2ax+cx^2},\qquad
f'(x)=c\frac{-B_1-aA+(C-cA)x+(aC+cB_1)x^2}{(1+2ax+cx^2)^2}.
\]

分子求导时两项三次系数正好抵消。若 $\beta\ne0$ 且盒中分母处处非零，极小值在两个端点或盒内的实驻点取得。线性情形至多有一个驻点，导数恒零时整个区间等价。$\beta=0$ 时该状态目标恒零，保留原材料。候选同时包含可行的原材料，只有检测到超过舍入尺度的降低才替换，因而固定 $β,J,E$ 的无先验步不增加状态目标。

实现用分母最小点 $x_c=\operatorname{clip}(-a/c,\ell,u)$ 检查实区间上的极点和数值近奇异。其余非零 $\beta$ 在 $x=x_c+ut$ 坐标求根，将场换为 $uE$，电流换为 $J-x_cE$，并记

\[
d_0=|1+\beta x_c|^2,\quad d_1=\operatorname{Re}\bigl[(1+\beta x_c)^*\beta u\bigr],\quad d_2=|\beta u|^2.
\]

以换元后数据计算 $A,B_1,C$，驻点方程的常数、一次、二次系数依次为 $-d_0B_1-d_1A, d_0C-d_2A, d_1C+d_2B_1$。二次系数非零时先按最大系数归一化，再用 $q=-\tfrac12(b+\operatorname{sign}(b)\sqrt{b^2-4ac})$ 构造 $q/a,c/q$，此处 $a,b,c$ 是二次方程的系数，$b=0$ 时选正号。目标比较直接评估未展开的残差，避免在接近零残差时相减几个大数。源求和和候选打分均为 $O(n n_s)$。

正实 $\beta$ 沿用原 CIE 的实修正对比度读出。令 $u_\beta=\beta x/(1+\beta x)$，残差为 $\beta J-u_\beta(E+\beta J)$。在映射的盒中截断加权实最小二乘解，再反变换到 $x$。共用的 smooth/TV 可用同一个实梯度优化器。加入先验后即有跨像素耦合，只有评估并比较完整固定 $\beta$ 的材料目标才可断言总目标单调。

## 复残差的梯度与共轭路径

令 $p=\beta/(1+\beta x)$、$r_0=J-xE$、$r=pr_0$。逐源有

\[
\frac{\partial r}{\partial x}=-\frac{\beta(E+\beta J)}{(1+\beta x)^2},\qquad
f'(x)=-|p|^2\left(\operatorname{Re}\sum_s w_s\overline{r_{0s}}E_s
+\operatorname{Re}(p)\sum_s w_s |r_{0s}|^2\right).
\]

固定实材料时，用 $P=\operatorname{diag}(p)$、$A_0=I-XG$ 记状态残差的电流导数。对复数 Hermitian 内积，

\[
K=P A_0,\qquad K^*=A_0^*P^*=(I-G^*X)P^*.
\]

若 $W_s=\operatorname{diag}(w_s)$，则状态项一阶变化为 $\operatorname{Re}\langle K^*(rW_s),\delta J\rangle_F$。可直接计算 $q=|p|^2r_0 W_s$，再传播 $q-G^*(Xq)$。接收梯度独立相加，逐源缺测由原端口掩码处理。这里 $P^*$ 的共轭和算子次序都影响结果。

当 $X$ 为实，

\[
|p|^2=\frac{|\beta|^2}{1+2\operatorname{Re}\beta\,x+|\beta|^2x^2}.
\]

因此 $\beta$ 和 $\bar\beta$ 给出完全相同的 CIE 联合目标、梯度、精确线步和材料读出。同初始化、当前空间、先验和更新次序下，仅由这些操作组成的确定性交替算法具有同一轨迹。若用残差形式分别计算，两条轨迹可有浮点舍入差。切换 $\beta$ 一般会改变状态度量及其相对数据项的权重，固定阶段的下降性质不能跨阶段使用。

在原物理兼容点 $J=XE$，若像素为内点、总场能量非零、没有材料先验且 $\beta\ne0$，线性化材料读出还有

\[
\delta\chi_i=\frac{\operatorname{Re}\sum_s w_s\overline{E_{is}}[(I-XG)\delta J]_{is}}{\sum_s w_s|E_{is}|^2}.
\]

每行的状态残差权重消去。该式只描述固定输入电流扰动到无先验材料读出的局部导数。

## 固定 $X$ 的传播与虚部符号

令 $M=I+\beta X, N=X(G+\beta I)$。辅助传播 $T_\beta=M^{-1}N$ 有

\[
I-T_\beta=M^{-1}(I-XG),\qquad
\det(I-T_\beta)=\frac{\det(I-XG)}{\det(M)},\qquad
\frac{\partial T_\beta}{\partial\operatorname{Im}\beta}=iM^{-1}X M^{-1}(I-XG).
\]

只要 $M$ 可逆，含外加场项 $M^{-1}XB$ 的迭代与原方程有相同固定点和可解性奇点。欧氏范数的严格收缩条件 $\sigma_{\max}(T_\beta)<1$ 等价于下面的矩阵正定，该等价直接来自 $I-T_\beta T_\beta^*=M^{-1}(MM^*-NN^*)M^{-*}$。

\[
H_\beta=MM^*-NN^*
=I-XGG^*X+2a[X-X\operatorname{Re}_H(G)X]-2bX\operatorname{Im}_H(G)X,
\quad b=\operatorname{Im}\beta.
\]

其中 $\operatorname{Re}_H(G)=(G+G^*)/2$，$\operatorname{Im}_H(G)=(G-G^*)/(2i)$。对照 $a\pm ib$、$b\ge0$ 时，两条路径具有相同的 $D=|I+\beta X|$。$T_\beta T_\beta^*$ 与 $D^{-1}NN^*D^{-1}$ 酉相似。后者在正虚部减负虚部时相差 $4bD^{-1}X\operatorname{Im}_H(G)XD^{-1}$，若离散出射算子满足 $\operatorname{Im}_H(G)\succeq0$，则由半正定序，每个按序奇异值在负虚部均不大于对应正虚部。该结论容许非正规 $G$，只比较相同实部和等幅相反虚部，不给出相对实轴的范数排序、谱半径排序或成像盆地排序。

D2 将内域算子换为 $G(k_0+i\alpha)$，沿用原 $B,S,Y$。它改变内部 Green 系数，辅助物理方程也随之改变。材料候选用 $G(k_0)$ 的原物理正演审计。

## 数值核验

从工作区根目录运行 `Gaussian/.venv_nn/bin/python .artifacts/hc_cie_parallel_20261129/track2_complex_homotopy/verify_math.py`。回执见 [verify_math.json](results/verify_math.json)。

- 对 48 个像素和 8 个 $\beta$ 的 384 个标量目标，用 257 点网格和局部有界优化参照。最大相对目标差为 $8.15\times10^{-16}$，目标没有测到增加。正实 $\beta$ 与旧 `_readout` 的材料最大相对差为 $1.26\times10^{-15}$。另外覆盖零权重、零 $β$、平坦、线性、近极点、单点盒及盒内极点拒绝。
- 材料残差及梯度的五点差分误差至多 $2.67\times10^{-11}$。在非正规被动例中，正负虚部的最大奇异值分别为 $1.25952$ 和 $0.983386$，传播矩阵虚部导数的相对误差为 $8.54\times10^{-13}$。
- 原 `la180_austria_rot0_eps3p5` 公开算子在 $\alpha=0.35\,\mathrm{m}^{-1}$ 上，用直接 Bessel/Hankel 系数检查 FFT Green 和 $\partial_\alpha G$，相对误差分别为 $2.01\times10^{-15}$ 和 $1.07\times10^{-11}$。复伴随误差 $1.70\times10^{-15}$，沿实、虚电流方向的目标梯度差分误差至多 $4.32\times10^{-12}$。未读取真材料，未运行反演或完整物理正演。

## 圆弧与状态权重

设 $R=u_r+i v_r$ 且 $b=\operatorname{Im}\beta\ne0$。用 $x=R/[\beta(1-R)]\in\mathbb R$ 取虚部得 $a v_r-b(u_r-|R|^2)=0$，即
\[
(u_r-1/2)^2+(v_r+a/(2b))^2=|\beta|^2/(4b^2).
\]
线段端点对应 $R(\ell)$ 和 $R(u)$，圆弧的走向由实材料的增量确定。若 $b=0$，映射点沿实线段。

在同一个 $a>0$ 对照 F1 与 D1，逐点状态权重的比值为
\[
\frac{|p_{a+ib}(x)|^2}{|p_{a}(x)|^2}
=1+\frac{b^2(1+2ax)}{a^2(1+2ax+|\beta|^2x^2)}.
\]
增量在 $x=0$ 最大，$x>0$ 时单调下降。这个可反验的作用是相对加强低对比格上的状态残差，并改变状态/数据的相对权重。固定材料传播中的符号效应没有进入权重。

[求解器连接检查](results/verify_solver_wiring.json)包含圆弧、权重比、权重差分、完整 current 线步、材料精修梯度以及原物理 LU 的独立对照。
