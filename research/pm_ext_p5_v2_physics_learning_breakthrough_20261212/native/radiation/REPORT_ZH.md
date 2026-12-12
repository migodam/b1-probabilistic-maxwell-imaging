# 五频 24³ 离散 Maxwell 映射在整个材料盒上可解、连续并严格无源

**结论。** 采用[高分辨率基准的实际求积规则](../../../port_maxwell_highres_3d_benchmark_20261211/physics.py)，在精确算术下，任意实材料 \(x\in[0,5.5]^{24^3}\) 和 2.40、3.00、3.60、4.20、4.60 GHz 任一频率，均有

\[
 \sigma_{\min}(I-GX)>3.35\times10^{-6},\qquad
 \mathcal H(Z)\succeq0.128057 I,\qquad
 \sigma_{\min}(I-\Gamma S_{bb})>0.20567 .
\]

这里 \(G\) 含源格体积，\(X\) 含材料损耗，\(\mathcal H(Z)=(Z+Z^H)/2\)。最后一项对该装置的三种有耗负载及任意编排成立。阻抗结论同时覆盖 16 个主端口和加入两个开路探头后的 18 口系统。**只要激励与反应使用同一个入射矩阵的普通转置，精确模型中的开路阻抗、主端口散射和带载四口散射均严格互易。** 场、端口量、开路探头电压与带载波对材料连续，在每点邻域内实解析。因此[信息维数证明](../INFORMATION_ZH.md)可以在整个材料盒上调用这些性质，允许材料取到空气和饱和端点。

此处的算子是按代码指定节点、权重、自项、标量和端口位置定义的有限维方程。证明没有把代码中的近邻项、端口求积或自项换成理想连续介质。末两节分别处理静态系数舍入和实际程序的限制。逐次量化、有限精度卷积与迭代停止并不继承数学意义下的连续性或逐位互易性。

[逐频有理数界](certificate.csv) · [公共常数](constants.json) · [纯标准库证明复算](bounds.py) · [实际系数检查](stencil.csv) · [复核脚本](check_stencil.py)

## 一、与程序对应的有限维方程

采用 \(e^{-i\omega t}\) 和 3 GHz 自由空间波长单位。频率 f 以 GHz 计，参数为

\[
 h=\frac{1.25}{24}=\frac{5}{96},\quad v=h^3,\quad
 k=\frac{2\pi f}{3},\quad t=kh<0.502,\quad
 \eta=\frac{0.06}{f},\quad \alpha=1+i\eta,\quad
 R=\frac{k^3}{6\pi},\quad\gamma=\frac{0.72}{R}.
\]

把三分量按体素归组，仅改变数组顺序。令 \(X=\alpha\,\operatorname{diag}(x)\otimes I_3\)。对给定源 \(b\)，场 \(E\) 和极化 \(J\) 满足

\[
 E-GJ=b,\qquad J=XE .
\]

[核函数 dyadic](../../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py) 给出非零距离处的并矢，其中 \(r=\|z\|\)，\(e=z/r\)，

\[
 D(z)=\frac{e^{ikr}}{4\pi r}
 \left[k^2(I-ee^\top)+\left(\frac{ik}{r}-\frac{1}{r^2}\right)(I-3ee^\top)\right].
\]

固定 \(\mathrm{fine}=\mathrm{True}\)。体素中心为 \(r_i\)，格偏移 \(m=(r_i-r_j)/h\) 为整向量。[Fixture](../../../port_maxwell_highres_3d_benchmark_20261211/physics.py) 中的三种体积块分别是

- \(\|m\|_\infty\ge3\) 用 \(vD(h(m+\delta))\) 的八点等权平均，各坐标独立取 \(\pm1/\sqrt6\)。
- \(1\le\|m\|_\infty\le2\) 用同一表达式，各坐标独立按三角密度 \(1-|s|\) 在 \([-1,1]\) 的左右半段各做五点 Gauss–Legendre 求积。共有 \(5^3-1=124\) 个近偏移。
- \(m=0\) 用 \((2k^2L-1)I_3/3\)，\(L\) 为下文写出的三维 Duffy 求积值。

端口 a 的位置为 \(p_a\)，实单位极化为 \(d_a\)。记 \(P\le18\) 为端口数，通常取 16 或 18。入射矩阵 B 有 \(3\cdot24^3\) 行和 P 列。每个 \(3\times1\) 块 \(B_{ia}\) 是 \(D(r_i+h\xi-p_a)d_a\) 在各轴 \(\xi_\ell=\pm1/\sqrt{12}\) 上的八点等权平均。它没有体积因子。端口直达矩阵为

\[
 D_{\rm p,ab}=
 \begin{cases}
 d_a^\top D(p_a-p_b)d_b,&p_a\ne p_b,\\
 iR\,d_a^\top d_b,&p_a=p_b .
 \end{cases}
\]

同位置的两个极化也用第二行。串联阻抗 \(z_s=0.13+0.18i(f/3-3/f)\)。给开路基底施加电流向量 c，取 \(b=Bc\)。阻抗和背景为

\[
 Zc=z_s c-i\gamma(D_{\rm p}c+v B^\top J),\qquad Z_0=z_sI-i\gamma D_{\rm p}.
\]

这对应程序中的 port_factor、_make_incident、_background_impedance 和 evaluate。这里保留双线性转置 \({}^\top\)。后文用 \({}^H\) 表示共轭转置，以 \(\mathcal I(A)=(A-A^H)/(2i)\) 表示方阵的厄米虚部。只有复对称矩阵的 \(\mathcal I(A)\) 才等于逐项虚部。

## 二、用球面积分构造同时覆盖体素和端口的正半定矩阵

记 \(n\in S^2\)，\(d\mu=d\Omega/(4\pi)\)，\(Q(n)=I-nn^\top\)。沿 z 的方向取极轴，有

\[
 \int_{S^2} e^{ikn^\top z}\,d\mu=\frac12\int_{-1}^{1}e^{ikr u}\,du
 =\frac{\sin(kr)}{kr}.
\]

令 \(g(r)=e^{ikr}/(4\pi r)\)。由 \(g'/g=ik-1/r\)、\(g''/g=-k^2-2ik/r+2/r^2\)，代入 \(\nabla\nabla^\top g=g''ee^\top+(g'/r)(I-ee^\top)\) 得 \(D=(k^2I+\nabla\nabla^\top)g\)。对 \(\operatorname{Im}g=k\,\operatorname{sinc}(kr)/(4\pi)\) 求导，球面紧且被积函数光滑，可以在积分内求导。得到

\[
 \operatorname{Im}D(z)=\frac{k^3}{4\pi}\int Q(n)e^{ikn^\top z}\,d\mu
 =\frac{3R}{2}\int Q(n)e^{ikn^\top z}\,d\mu .
\]

这里 \(\operatorname{sinc}(a)=\sin(a)/a\)，零处取 1。由于 \(\int Q\,d\mu=2I/3\)，虚部的零距离极限正好是 \(RI\)，与端口重合时的定义相符。

定义 \(G_F\) 在**所有**偏移上暂用八个远区节点，包括 \(m=0\)。它只用于构造比较矩阵。令

\[
 A(n)=\prod_{\ell=1}^3\cos(t n_\ell/\sqrt6),\qquad
 C(n)=\prod_{\ell=1}^3\cos(t n_\ell/\sqrt{12}).
\]

这是分别对远区偏移和端口体积节点在球面表示中求平均的精确权重。由 \(\cos u\ge1-u^2/2\) 及 \(\prod_j(1-b_j)\ge1-\sum_j b_j\) 对 \(0\le b_j\le1\) 成立，得到

\[
 A(n)\ge1-t^2/12>0.
\]

对任意体积向量 q 和端口向量 c，引入

\[
 F_q(n)=\sum_i e^{-ikn^\top r_i}q_i,\qquad
 F_c(n)=\sum_a e^{-ikn^\top p_a}d_a c_a .
\]

由于 \(Q^H=Q=Q^2\)，以下二次型非负，

\[
 \mathscr R(q,c)=\frac{3R}{2}\int
 \left\|Q\left[\sqrt{v A}\,F_q+\frac{C}{\sqrt A}F_c\right]\right\|^2\,d\mu\ \ge 0 .
\]

逐项展开。体积块为 \(q^H\mathcal I(G_F)q\)。交叉项为 \(2\operatorname{Re}(q^H\sqrt v\,\operatorname{Im}(B)c)\)，因为 \(Q,A,C\) 为实偶函数，方向 n 和 \(-n\) 的正弦项互消。端口块是将 \(\mathcal I(D_{\rm p})\) 的球面权重从 1 改为 \(C^2/A\) 的矩阵。因而体积和端口的两种求积并不要求正好满足 \(A=C^2\)。只需用端口耗散吸收最后一块的偏差。

以后反复使用一个界。对标量权重 W、任意位移 z，取单位复向量 \(a,b\)，对球面积分应用 Cauchy 不等式，

\[
 \left|a^H\int Q e^{ikn^\top z} W\,d\mu\, b\right|
 \le \|W\|_\infty
 \left(\int\|Qa\|^2\,d\mu\int\|Qb\|^2\,d\mu\right)^{1/2}
 =\tfrac23\|W\|_\infty .
\]

故含 \(3R/2\) 系数的每个块，其谱范数不超过 \(R\|W\|_\infty\)。体积块还须乘 v。

## 三、核算近邻、自项和两种端口权重的差异

### 近邻

对任意实 a，

\[
 0\le\cos a-1+a^2/2\le a^4/24.
\]

下界由 \(1-\cos a=2\sin^2(a/2)\le a^2/2\) 得出，上界由三次 Taylor 多项式的四阶余项得出。近邻一轴的对称离散变量 \(Y\) 满足

\[
 \mathbb E Y^2=2\int_0^1 y^2(1-y)\,dy=1/6,\qquad
 \mathbb E Y^4=2\int_0^1 y^4(1-y)\,dy=1/15 .
\]

半段五点 Gauss–Legendre 对九次及以下多项式精确。每个矩包含密度后的次数至多五。这里所用的高斯精确度可由多项式除法得到。任意次数不超过 \(2m-1\) 的多项式写成 \(P_m a+b\)，\(P_m\) 为 m 次 Legendre 多项式，a、b 次数不超过 \(m-1\)。第一项在节点处及积分后均为零，第二项由插值权重精确积分。权重为正也可由各基函数平方的积分得到。

远区分布一轴的二阶矩同为 \(1/6\)，四阶矩为 \(1/36\)。两种余项均非负，故一轴特征函数之差的绝对值至多为 \((t n_\ell)^4/360\)。三个因子的模均不超过 1，逐项替换并使用 \(\sum_\ell n_\ell^4\le1\)，三维权重之差不超过 \(t^4/360\)。每个近邻块的厄米虚部偏差不超过 \(vRt^4/360\)。

### 自项

令 \(\langle\cdot\rangle_{20}\) 表示 \([0,1]^3\) 上每轴二十点的张量积 Gauss–Legendre 求积。设

\[
 \rho=u\sqrt{1+y^2+z^2},\quad
 w=24u^2(1-u)(1-uy)(1-uz),\quad
 L=h^3\left\langle w\frac{e^{it\rho}}{4\pi h\rho}\right\rangle_{20}.
\]

原代码自项的虚部是 \(vR\langle w\,\operatorname{sinc}(t\rho)\rangle_{20} I\)。下面三个数都是有限求积的精确值，

\[
 \langle w\rangle_{20}=1,\qquad
 \langle w\rho^2\rangle_{20}=1/2,\qquad
 \langle w\rho^4\rangle_{20}=11/30.
\]

确实，三个多项式的各轴最高次数至多 9。乘积三角分布按八个正负象限、三个最大坐标分域，在一个子域内作 \((u,uy,uz)\) 代换，Jacobian 为 \(u^2\)，恰好给出 w。一维二阶和四阶矩分别为 \(1/6,1/15\)，所以平方半径均值为 \(3/6\)，四次矩为 \(3/15+6/36\)。[证明脚本](bounds.py) 也直接展开并按有理数积分。

远区比较自项在符号翻转及轴置换下不变，必为标量矩阵。八个比较节点半径都为 \(h/\sqrt2\)。在球面积分取迹，\(\operatorname{tr}Q=2\)，得该标量为 \(vR\operatorname{sinc}(t/\sqrt2)\)。由 \(\operatorname{sinc}(a)=\int_0^1\cos(as)\,ds\)，

\[
 0\le\operatorname{sinc}(a)-1+a^2/6\le a^4/120 .
\]

两自项的二阶项相等，四阶余项之差的绝对值不超过较大的 \((11/30)t^4/120=11t^4/3600\)。常数 \(-I/3\) 只作用于实部，没有消失在场方程中。

### 合并体积块

设 \(\Delta=\mathcal I(G)-\mathcal I(G_F)\)。把每个块的谱范数记为非负矩阵 \(M_{ij}\)。任意分块向量 q 满足 \(\|(\Delta q)_i\|\le\sum_j M_{ij}\|q_j\|\)。逐行用带权 Cauchy 不等式并对行求和，得到

\[
 \|\Delta q\|^2\le
 \left(\max_i\sum_j M_{ij}\right)
 \left(\max_j\sum_i M_{ij}\right)\|q\|^2 .
\]

行列各至多 124 个近偏移加一个自项，故

\[
 \|\Delta\|_2\le\varepsilon_G
 =vR\,t^4\left(\frac{124}{360}+\frac{11}{3600}\right),\qquad
 \mathcal I(G)\succeq-\varepsilon_G I .
\]

这一估计保留原有限立方域，边缘缺少的相互作用只会减小行和上界。

### 端口块

一轴上 \(C_\ell^2=(1+\cos(t n_\ell/\sqrt3))/2\)，与 \(A_\ell\) 具有相同二阶项 \(1-(t n_\ell)^2/12\)。余项分别在 \([0,(t n_\ell)^4/432]\) 与 \([0,(t n_\ell)^4/864]\) 中。再次使用乘积差和 A 的下界，

\[
 \left\|C^2/A-1\right\|_\infty\le
 d_{\rm p}=\frac{t^4}{432(1-t^2/12)} .
\]

每个端口对的偏差至多为 \(R d_{\rm p}\)，因为极化是实单位向量。P 口矩阵的谱范数偏差至多 \(P R d_{\rm p}\)。令

\[
 \mathcal M=
 \begin{pmatrix}
 G&\sqrt v\,B\\
 \sqrt v\,B^\top&D_{\rm p}
 \end{pmatrix}.
\]

将近邻、自项和端口改回程序的定义，交叉项仍完全一致，得到关键不等式

\[
 \boxed{\begin{bmatrix}q\\c\end{bmatrix}^{\!H}
 \mathcal I(\mathcal M)\begin{bmatrix}q\\c\end{bmatrix}
 \ge -\varepsilon_G\|q\|^2-P R d_{\rm p}\|c\|^2 .}
\]

## 四、场方程的可逆性与端口耗散

### 不除以材料，所以允许任意空气格

对任意场 E，记 \(J=XE\)。从 \(0\le x_i\le U=5.5\) 得 \(x_i^2\le U x_i\)，从而

\[
 -\operatorname{Im}(J^H E)=\eta\sum_i x_i\|E_i\|^2
 \ge \underbrace{\frac{\eta}{U(1+\eta^2)}}_{\beta}\|J\|^2 .
\]

设 \(b=(I-GX)E\)，则

\[
 \operatorname{Im}(J^Hb)=\operatorname{Im}(J^HE)-J^H\mathcal I(G)J
 \le-(\beta-\varepsilon_G)\|J\|^2 .
\]

若 \(a=\beta-\varepsilon_G>0\)，则 \(a\|J\|^2\le\|J\|\|b\|\)。\(J=0\) 时也有 \(\|J\|\le\|b\|/a\)。回到 \(E=b+GJ\) 得

\[
 \|E\|\le(1+\|G\|/a)\|b\|,\qquad
 \sigma_{\min}(I-GX)\ge\frac{a}{a+\|G\|}.
\]

令 \(b=0\) 就得到唯一零解，有限维方阵因而可逆。电流形式 \(I-XG\) 同样可逆，因为 \(I+X(I-GX)^{-1}G\) 与 \(I-XG\) 相乘得 I。整个推导没有求 \(X^{-1}\)。保留全部体素时，非零支撑的变化不会制造分母奇点。

### 无源性由同一组场得到

取 \(b=Bc,\ q=\sqrt v\,J\)。由场方程，

\[
 \begin{aligned}
 \begin{bmatrix}q\\c\end{bmatrix}^{\!H}\mathcal M
 \begin{bmatrix}q\\c\end{bmatrix}
 &=vJ^H(GJ+Bc)+c^H(D_{\rm p}c+vB^\top J)\\
 &=vJ^H E+c^H(D_{\rm p}c+vB^\top J).
 \end{aligned}
\]

对阻抗公式取实部，\(\operatorname{Re}(-i z)=\operatorname{Im}z\)。代入上一式及第三节的下界，

\[
 \begin{aligned}
 c^H\mathcal H(Z)c
 &=0.13\|c\|^2+\gamma\left[
 \begin{bmatrix}q\\c\end{bmatrix}^{\!H}\mathcal I(\mathcal M)
 \begin{bmatrix}q\\c\end{bmatrix}-v\operatorname{Im}(J^HE)\right]\\
 &\ge (0.13-0.72P d_{\rm p})\|c\|^2+\gamma a\|q\|^2 .
 \end{aligned}
\]

因此只要材料耗散超过体积误差，且串联电阻实部超过端口求积差造成的上界，就有严格无源性。\(r=0.13-0.72P d_{\rm p}>0\) 还给出 \(\|Zc\|\ge r\|c\|\) 及 \(\|(I+Z)c\|\ge(1+r)\|c\|\)，因为复内积的实部不超过模长。所有主子块也继承相同的厄米下界。

### 五个频率的充分界

下表用 18 口的较保守界。误差项向上舍入，正余量及最小奇异值向下舍入。后者使用第六节的 \(\|G\|<663\)。这些是统一保证，不是典型物体的条件数估计。

| GHz | \(\varepsilon_G\) 上界 | \(a\) 下界 | \(\sigma_{\min}(I-GX)\) 下界 | \(0.72P d_{\rm p}\) 上界 | \(\lambda_{\min}\mathcal H(Z)\) 下界 |
|---:|---:|---:|---:|---:|---:|
| 2.40 | 0.000001554 | 0.00454106 | 0.000006849 | 0.000142 | 0.129858 |
| 3.00 | 0.000007410 | 0.00362749 | 0.000005471 | 0.000348 | 0.129652 |
| 3.60 | 0.000026551 | 0.00300291 | 0.000004529 | 0.000723 | 0.129277 |
| 4.20 | 0.000078109 | 0.00251876 | 0.000003799 | 0.001346 | 0.128654 |
| 4.60 | 0.000147660 | 0.00222347 | 0.000003353 | 0.001943 | 0.128057 |

对当前几何和求积，本证书的两个门槛也可写为

\[
 U<\min_f \frac{\eta}{(1+\eta^2)\varepsilon_G},\qquad
 \operatorname{Re}z_s>\max_f 0.72P d_{\rm p}.
\]

右端第一项大于 88.32005，第二项小于 0.001943。它们分别给出了本推导仍能覆盖的盒上界和足够的串联电阻。它们只是充分界，不预测实际极点，也没有把本次重建先验或装置参数改为这些数值。

## 五、互易、匹配、加载和连续性

### 互易需要同一入射矩阵

并矢满足 \(D(-z)=D(z)=D(z)^\top\)。远区和近邻的节点关于原点成对且等权，自项是标量阵。因此精确静态矩阵 \(G^\top=G\)，端口直达块 \(D_{\rm p}^\top=D_{\rm p}\)，复数材料仍有 \(X^\top=X\)。由 \((I-XG)X=X(I-GX)\)，

\[
 \left[X(I-GX)^{-1}\right]^\top=(I-XG)^{-1}X=X(I-GX)^{-1}.
\]

取同一个 B 作激励与反应，便有

\[
 Z=Z_0-i\gamma v B^\top X(I-GX)^{-1}B=Z^\top .
\]

这里的对称性不要求材料或核为实数，也不表示 \(Z=Z^H\)。若将反应擅改成共轭转置、采用不一致的体积权重或不同精度的两套 B，上式就不能保证严格对称。

### 主端口匹配与开路探头

以下把 16 口主子块记为 \(Z_m\)，探头与主口交叉块记作 \(Z_{hm}\)。归一化参考阻抗为 1。\(I+Z_m\) 可逆，且

\[
 S=I-2(I+Z_m)^{-1}=(Z_m-I)(I+Z_m)^{-1},\qquad S^\top=S.
\]

展开 \((I+Z_m)^H(I+Z_m)-(Z_m-I)^H(Z_m-I)\)，结果为 \(4\mathcal H(Z_m)\)。两边分别左乘 \((I+Z_m)^{-H}\)、右乘 \((I+Z_m)^{-1}\)，得到

\[
 I-S^HS=4(I+Z_m)^{-H}\mathcal H(Z_m)(I+Z_m)^{-1}\succ0 .
\]

因此 \(\|S\|_2<1\)。开路探头电流为零，探头电压的一半由 \(Z_{hm}(I+Z_m)^{-1}\) 作用在主端口入射波上得到。实现为方便存储把不驱动的两列填零，这个 18×18 容器整体不能当作对称的散射矩阵。互易性属于原 18 口阻抗及主 16 口散射。

还可以先在体积方程中消去匹配电流。记 \(B_m\) 为主端口的入射矩阵，对匹配入射 a，联合系统为

\[
 \begin{bmatrix}
 I-GX & -B_m\\
 -i\gamma v B_m^\top X & I+Z_{0,m}
 \end{bmatrix}\begin{bmatrix}E\\c\end{bmatrix}
 =\begin{bmatrix}0\\a\end{bmatrix}.
\]

先消去场，第二行的 Schur 补是 \(I+Z_m\)，故联合系统可逆。空气状态 \(I+Z_{0,m}\) 也可逆，先消去 c 便证明 \(I-(G+i\gamma v B_m(I+Z_{0,m})^{-1}B_m^\top)X\) 可逆。这给出了只求部分匹配激励时所需的同一可逆条件。

### 开关负载

[开关模型](../../../port_maxwell_parasitic_ceiling_break_20261209/design.py) 三个状态均含正实电阻。前两种的串联电抗只影响虚部，第三种的并联支路阻抗含 \(1/(g-i b)\)，其实部 \(g/(g^2+b^2)>0\)。在规定的正 R、L、C 容差下同样成立。对任一负载阻抗 z，

\[
 |z+50|^2-|z-50|^2=200\operatorname{Re}z>0.
\]

[基准合同](../../../port_maxwell_highres_3d_benchmark_20261211/contract.py) 使用双程 2 dB 衰减，故对角反射矩阵 \(\|\Gamma\|_2\le10^{-0.1}<0.79433\)。将四个主动口记为 a，其余十二个口记为 b。因为 \(\|S_{bb}\|\le\|S\|<1\)，

\[
 \sigma_{\min}(I-\Gamma S_{bb})\ge1-\|\Gamma\|\|S_{bb}\|>0.20567 .
\]

这与[实际加载顺序](../../../port_maxwell_parasitic_ceiling_break_20261209/network.py)一致。对任意 \(\|\Gamma\|\le1\) 的负载也保持可逆，但没有使用 2 dB 时不能沿用 0.20567 的界。带载四口为

\[
 S_\Gamma=S_{aa}+S_{ab}(I-\Gamma S_{bb})^{-1}\Gamma S_{ba}.
\]

由 \((I-\Gamma S_{bb})^{-1}\Gamma=\Gamma(I-S_{bb}\Gamma)^{-1}\) 和 \(\Gamma^\top=\Gamma\)，中间因子与普通转置相同。故 \(S_\Gamma=S_\Gamma^\top\)。设主端口上的入射和出射波为 \(u,w\)，则 \(w=Su\)，\(u_b=\Gamma w_b\)。主动激励非零时

\[
 \|w_a\|^2+\|w_b\|^2<\|u_a\|^2+\|\Gamma w_b\|^2
 \le\|u_a\|^2+\|w_b\|^2 .
\]

消去 \(\|w_b\|^2\) 得带载四口也严格无源。因为 \(\|S_\Gamma\|<1\)，所以 \(I\pm S_\Gamma\) 均可逆，带载阻抗 \(Z_\Gamma=(I+S_\Gamma)(I-S_\Gamma)^{-1}\) 也可逆。展开可得

\[
 \mathcal H(Z_\Gamma)=(I-S_\Gamma)^{-H}
 (I-S_\Gamma^H S_\Gamma)(I-S_\Gamma)^{-1}\succ0 .
\]

可逆性是指场、匹配条件、负载消元和端口阻抗。无需 \(S\) 或 \(S_\Gamma\) 本身可逆，完全匹配的方向允许散射为零。等价阻抗形式下被动终端满足 \(\mathcal H(Z_L)\succeq0\)，于是 \(\mathcal H(Z_{bb}+Z_L)\succeq rI\)，以阻抗作消元同样可解。

### 为什么上述信息映射可用于连续性定理

\(X\) 对实材料坐标线性，所有离散矩阵条目在固定工况下都是常量或这些坐标的多项式。每个逆矩阵可写成伴随矩阵除以行列式。上述可逆性说明分母在整个闭盒不为零。连续性还给出每个盒内或边界点的一个开邻域，其上相同分母仍不为零。因此全场、开路阻抗、主口散射、任一定义好的固定开关响应和探头读数均有实解析延拓，取实部、虚部或互易上三角都保持连续。

这只涉及固定装置。任意另接的上游分式线性变换还必须在所讨论信号上分母可逆。若要对所选自适应策略本身声称连续，也须另证其分支逻辑的连续性。[信息维数证明](../INFORMATION_ZH.md) 使用固定的开路量作连续映射，不需要假设后续选码、量化或反演算法连续。

## 六、固定系数误差能容纳到什么程度

本节为独立的扰动结论。先给一般门槛，再代入只在生成系数后做一次 binary32 舍入的情形。每次材料值仍按实数输入，矩阵乘法和线性求解仍按精确算术进行。

### 一般充分条件

令 \(\widetilde G=G+E_G\)，激励为 \(B_{\rm i}=B+E_{\rm i}\)，反应为 \(B_{\rm o}^\top=(B+E_{\rm o})^\top\)，背景为 \(Z_0+E_0\)。设

\[
 e_G=\|E_G\|,\quad e_B=\sqrt v(\|E_{\rm i}\|+\|E_{\rm o}\|),\quad
 e_0=\|\mathcal H(E_0)\|,\quad a'=\beta-\varepsilon_G-e_G .
\]

这里允许不对称误差。由于 \(\|\mathcal I(E_G)\|\le\|E_G\|\)，只要 \(a'>0\)，第四节的唯一性证明原样成立。对端口，把第二节的联合矩阵换成新体积块、右上块和左下块。其虚部二次型相对理想值的下降至多为

\[
 e_G\|q\|^2+e_B\|q\|\|c\| .
\]

确实，右上扰动的绝对贡献不超过 \(\sqrt v\|E_{\rm i}\|\|q\|\|c\|\)，左下同理。第四节的功率展开使用实际激励的同一场，因而仍然成立。对 q 的范数配方得

\[
 c^H\mathcal H(\widetilde Z)c
 \ge(r-e_0)\|c\|^2+
 \gamma(a'\|q\|^2-e_B\|q\|\|c\|)
 \ge\left(r-e_0-\frac{\gamma e_B^2}{4a'}\right)\|c\|^2 .
\]

所以 \(a'>0\) 和 \(r>e_0+\gamma e_B^2/(4a')\) 是同时保证场可逆与端口严格无源的一组充分条件。若还要严格互易，则仍需 \(\widetilde G^\top=\widetilde G\)、\(B_{\rm i}=B_{\rm o}\) 及对称的背景阻抗。

### 体积矩阵范数的一个纯解析上界

并矢的两个横向特征值相同，去掉 \(e^{ikr}/(4\pi r^3)\) 后为 \((kr)^2+ikr-1\)，纵向为 \(2-2ikr\)。于是

\[
 \|vD(hy)\|_F
 =L_t(s):=\frac{\sqrt{2(ts)^4+2(ts)^2+6}}{4\pi s^3},\qquad s=\|y\|.
\]

平方展开为 \(s^{-2},s^{-4},s^{-6}\) 的正线性组合，故 \(L_t\) 随 s 下降。以下对每个格偏移先取节点 Frobenius 范数再按正权重求和。将该主控量对所有偏移求和，即为每一行、每一列的块范数和上界，也可控制逐项舍入误差。记 \(j=\|m\|_\infty\)，第 j 层最多有 \(24j^2+2\) 个格偏移。

1. 近邻第一层取绝对值为 1 的坐标。由对称性，节点距离不小于 \(1+Y\)，这里 Y 服从第三节的一轴求积。因 \(0<1+Y<2\)，有 \(L_t(1+Y)\le3.2/[4\pi(1+Y)^3]\)。设 \(x_i,w_i\) 是 \([-1,1]\) 上五点 Gauss–Legendre 节点和权重。正半段对 \(\mathbb E(1+Y)^{-3}\) 的贡献不超过 1。负半段贡献恰为 \(2\sum_i w_i/(1-x_i)^2\)。令
\[
 p(x)=\frac{1-P_5(x)}{1-x}
 =\frac{8-7x-7x^2+63x^3+63x^4}{8}.
\]
由于 \(P_5(x_i)=0\)，从八次多项式的高斯精确性得 \(\sum_i w_i/(1-x_i)^2=\int_{-1}^1p(x)^2dx=30\)。所以第一层总计至多 \(26\cdot3.2\cdot61/(4\pi)\)。
2. 近邻第二层距离至少为 1，故贡献至多 \(98\cdot2.6/(4\pi)\)。
3. 远区 \(3\le j\le23\) 的每个节点距离至少 \(l_j=j-0.41\)，因为 \(1/\sqrt6<0.41\)。根号内各项分别开方相加给出上界，总和不超过
\[
 \sum_{j=3}^{23}\frac{24j^2+2}{4\pi}
 \left(\frac{1.42t^2}{l_j}+\frac{1.42t}{l_j^2}+\frac{2.45}{l_j^3}\right).
\]
4. 自项满足 \(|L|\le24h^2\langle u\rangle_{20}/(4\pi)=3h^2/\pi\)。这是因为 \(\rho\ge u\) 且三个衰减因子均不大于 1。自项矩阵的 Frobenius 范数不超过 \(1.74(1/3+2t^2/\pi)\)。

以上四项以 \(t\le0.502\) 作统一代入，总和小于 662.250。由前述行列和不等式，取整得 \(\|G\|<663\)。该界故意不依赖未知材料的形状与稀疏度。

### 入射矩阵范数

主端口中极轴坐标绝对值至多为 0.46，方位依次为 \(5^\circ+45^\circ j\)。最大横向坐标的绝对值至少为

\[
 1.10\sqrt{1-0.46^2}\cos(40^\circ)
 >1.10\cdot0.887\left[1-\tfrac12(2\pi/9)^2\right].
\]

所以每个主端口距边长 1.25 的求积盒至少 0.1129。两个探头的竖直坐标绝对值分别为 1.01 和 0.96，故距离至少 0.335。所有体素求积节点均在盒内。保守取 \(\delta=0.11,\ k<9.64\)，用并矢范数的单调性、实单位极化和平均权重，得到

\[
 \sqrt v\|B\|_F \le
 \sqrt{1.25^3\cdot18}\,
 \frac{\sqrt{2(9.64\delta)^4+2(9.64\delta)^2+6}}{4\pi\delta^3}<1200 .
\]

### 一次性 binary32 系数舍入

若先用精确求积式产生 G 与 B，再将每个实部、虚部独立舍入到最近的 IEEE binary32 值，且不溢出、保留渐进下溢，则标量舍入误差至多 \(2^{-24}|z|+2^{-150}\)。这是常规格点半个末位单位的相对界，最小次正规格间距为 \(2^{-149}\)。上述范数界也排除了系数溢出。对每个 \(3\times3\) 复块，舍入误差的 Frobenius 范数至多为原 Frobenius 范数的 \(2^{-24}\) 倍加 \(\sqrt{18}\,2^{-150}\)。即便对 \(47^3\) 个全偏移求和，绝对尾项仍小于 \(2^{-100}\)。B 的加权绝对尾项不超过 \(\sqrt{2v\cdot3\cdot24^3\cdot18}\,2^{-150}<2^{-100}\)。因此可以取

\[
 e_G\le663\cdot2^{-24}+2^{-100},\qquad
 e_B\le2(1200\cdot2^{-24}+2^{-100}).
\]

后者允许激励与反应任一边不舍入或两边都在误差界内。背景按原精确式保留，取 \(e_0=0\)。逐频代入一般充分条件，仍有

\[
 a'>0.002183,\qquad
 \lambda_{\min}\mathcal H(\widetilde Z)>0.128057 .
\]

这是对固定系数误差的包容范围。假定使用一套固定的对称舍入 G、同一套舍入 B 和对称背景，严格互易与连续性仍可保留。若先后两套 B 不同，耗散界仍有效，但一般不再有对称性保证。

## 七、实际实现的检查和复算

### 有理数证明与浮点检查分列

[bounds.py](bounds.py) 使用标准库有理数运算。用 \(\tan(4\arctan(1/5))=120/119\)，再减 \(\arctan(1/239)\) 得正切为 1 且角度位于第一象限，因此 \(\pi=16\arctan(1/5)-4\arctan(1/239)\)。反正切交错级数相邻两次截断给出上下界，脚本核定 \(3.14159265358979<\pi<3.14159265358980\)。所有后续上、下界计算都使用有理数，并在写入时向外舍入。脚本还直接积分自项所需三个矩及五阶 Legendre 多项式的端点商平方，检查公共常数和逐频不等式。证明与任何体模、测试材料或全波残差记录无关。

[check_stencil.py](check_stencil.py) 是另外一项数值检查。它直接调用原类的三项静态装配方法，读取代码给出的 18 个名义位置、极化、体素几何、求积节点与权重。每个频率扫描 103,823 个偏移，按

\[
 \sum_m\left\|
 \frac{G_{32}(m)-G_{32}(-m)^H}{2i}
 -\operatorname{Im}G_{F,64}(m)
 \right\|_F
\]

检查存储模板和八点远区比较核的差。取反向块是为了正确纳入实际模板微小的不对称。另以 36 个极向高斯节点和 88 个均匀方位角交叉核对背景阻抗的厄米部分和一个偏心位置的全部 18 个入射虚部。这里的双精度参考及角度积分均为数值诊断，未用于替代前面的全方向证明。

| GHz | 实际模板与比较核之差的块范数和 | 反向不对称最大模 | \(\sqrt v\|B_{32}-B_{128}\|_F\) | 空气背景最小厄米特征值 |
|---:|---:|---:|---:|---:|
| 2.40 | 1.546×10⁻⁶ | 2.610×10⁻¹⁶ | 2.806×10⁻⁷ | 0.4513 |
| 3.00 | 5.054×10⁻⁶ | 1.967×10⁻¹⁶ | 4.310×10⁻⁷ | 0.5036 |
| 3.60 | 1.510×10⁻⁵ | 7.290×10⁻¹⁷ | 6.224×10⁻⁷ | 0.6090 |
| 4.20 | 3.977×10⁻⁵ | 2.090×10⁻¹⁶ | 8.447×10⁻⁷ | 0.5798 |
| 4.60 | 7.069×10⁻⁵ | 1.504×10⁻¹⁶ | 1.014×10⁻⁶ | 0.6000 |

全部角度交叉核对中，背景最大差 \(6.00\times10^{-15}\)，入射虚部最大差 \(1.20\times10^{-13}\)。这说明符号、体积归一和端口极化与比较公式相符。实际存储的相反偏移并非逐位相同。母程序以 `_B` 的 complex64 作为部分迭代源，反应用 `_B128_t`。[CUDA 后端](../../gpu.py) 还会用较高精度重算残差。每次输入材料的量化、实机数学库的舍入、FFT、支撑裁切、判停和缓存都可能造成输入到程序输出的不连续或微小非互易。这里没有把这些运行误差归入一次性舍入，也没有为全部硬件构造区间算术验证。严格信息上限针对前述精确离散映射。精确相同的开路量再经过同一个确定性变换仍相同，求解近似引入的差异则应独立核查。

[实际系数全表](stencil.csv) · [运行时钟](clock.json)。本次静态数值核对使用低优先级单线程，累计 CPU 3.25 秒，含节流墙钟 19.14 秒，平均 0.170 核。全波场解零次，材料和实测文件读取零次。

### 复算命令

在项目根目录执行。第一条 Python 命令只需标准库，产生 certificate.csv 与 constants.json。第二条需 NumPy、SciPy 和同一仓库中的原始物理代码，产生 stencil.csv 与 clock.json。两条命令均不读取观测设计包或测试目录。

```bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
R="$U/native/radiation"
D=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/radiation/replay
PY=Gaussian/.venv_nn/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 19 "$PY" -B "$R/bounds.py" --out "$D"
nice -n 19 "$PY" -B "$R/check_stencil.py" --out "$D"
```
