# 电位移 D-CIE 的等价性、界面离散与收缩边界

**固定材料时，归一化电位移 \(d=\varepsilon_r E\) 给出精确的 Maxwell 体积分方程。采用常见的极化电流残差后，最自然的 D 方程恰好是 \(\beta=1\) 的 E-CIE-I。** 两种可能改变成像的机制分别是改变近似解的残差度量，以及让网格上的法向通量真正连续。本轮把前者放进二维盲反演，把后者独立实现为开放域的二维、三维小网格正演核验。两者的证据范围各有边界。

## 三行物理方程

采用 \(e^{-i\omega t}\)、均匀背景 \((\varepsilon_b,\mu_b)\)、无磁性对比和无自由界面电荷。定义 \(\varepsilon_r=\varepsilon/\varepsilon_b\)、\(\chi=\varepsilon_r-1\)、\(d=D_{\rm SI}/\varepsilon_b\)、\(P=P_{\rm SI}/\varepsilon_b\)、\(q=\chi/(1+\chi)\)。项目的“电流” \(P\) 与 SI 极化电流相差因子 \(-i\omega\varepsilon_b\)。令 \(B\) 为入射电场，\(S_k P=g_k*P\)，\(\mathcal G=(k_b^2 I+\nabla\nabla\!\cdot)S_k\)，\(\mathcal R\) 为域外接收端口的线性投影。将源支撑外的 \(P\) 延拓为零。

\[
\begin{aligned}
 E&=B+\mathcal G P,\qquad &P=\chi E,\qquad y=\mathcal R P,\\
 d&=E+P=B+(I+\mathcal G)P,\qquad &P=q\,d,\\
 [I-(I+\mathcal G)M_q]d&=B,\qquad &y=\mathcal R M_qd .
\end{aligned}
\]

\(M_q\) 表示空间乘法，乘法与 Green 算子的次序不能交换。要求 \(\varepsilon_r^{-1}\) 存在且有界。空气 \(\chi=q=0\) 的物理电流自动为零，程序全程无须除以 \(q\)。二维 TE 约定 \(E=(E_x,E_y), H=(0,0,H_z),\partial_z=0\)，使用 \(g_k=iH^{(1)}_0(k_br)/4\) 及平面梯度；三维使用 \(e^{ik_br}/(4\pi r)\) 和三分量梯度。同一行推导适用于两者。二维垂直电场 \(E_z\) 的 TM 标量数据不能检验平面内的法向电场跃变。

分布意义下 \((\Delta+k_b^2)S_k P=-P\)，故 \(\nabla\cdot\mathcal G P=-\nabla\cdot P\)，\(I+\mathcal G=\operatorname{curl}\operatorname{curl}S_k\)。在无入射自由电荷区域，合成场 \(d_P=B+(I+\mathcal G)P\) 对任意试探电流都满足 \(\nabla\cdot d_P=0\)。在界面上，取法向从负侧指向正侧，\([a]=a^+-a^-\)，有 \([d_n]=0,\ [E_t]=0,\ [E_n]=-[P_n]\)。束缚面电荷为 \(-\varepsilon_b[P_n]\)。法向 D 连续可减轻某些界面的表示误差；在切向电场非零的平面界面，\(d_t=\varepsilon_r E_t\) 本身发生阶跃。

Yin、Wang、Xu、Zhou、Zhong、Chen 的 EFDLM 在三维无损、已知材料正问题中采用体 rooftop 通量基与测试函数。原文式 (1)–(6)、(11)、(14)–(18) 给出归一化对比度、\(\varepsilon^{-1}\) 赋权质量矩阵、基函数和 Green 自项。该研究的数值结论来自预测内部场的级联网络。本轮没有训练网络，待估量是材料及盲外推端口。 [EFDLM 作者全文](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Yin_TAP_2022.pdf)

## 与 NIE、CIE-I 在什么情况下完全重合

对任意实 \(\beta\ge0\)，设 \(\varepsilon_\beta=1+\beta\chi,\ c_\beta=\chi/\varepsilon_\beta\)，并定义 \(u_\beta=E+\beta P\)。恒等地

\[
 P=c_\beta\{B+(\mathcal G+\beta I)P\},\qquad
 r_\beta=P-c_\beta\{B+(\mathcal G+\beta I)P\}=\frac{r_E}{1+\beta\chi},\qquad
 r_E=P-\chi(B+\mathcal GP).
\]

\(u_0=E,\ u_1=d\)。Zhong、Xu 的三维 CIE-I 式 (5) 用 \(R=\beta\chi/(1+\beta\chi)\)，原式的电流残差为 \(\beta r_\beta\)，且式 (15) 将其平方同数据残差分别归一。以上 \(r_0=r_E\) 是局部乘子已除去常数 \(\beta\) 后的 LSIE 极限。不同阶段若更改该常数，比较时要同步换算数据和状态的权重。2016 NIE 与 2019 CIE-I 的原文迭代还包含确定性电流、低频 Fourier 辅助子空间、材料读出和分阶段更新。本轮阶段 \((8,2,0.5)\)、\((6,1,0.5)\) 是在共同二维矢量算子与共同软电流空间上的适配。 [2016 NIE 作者版本](https://www.researchgate.net/publication/296475773_A_New_Integral_Equation_Method_to_Solve_Highly_Nonlinear_Inverse_Scattering_Problems) · [2019 CIE-I 原文 §2](https://www.mdpi.com/2313-433X/5/2/27)

在任意近似电流上，\(r_D=P-q\,d_P=r_E/(1+\chi)=r_1\)。对 D 方程再加局部移位 \(\tau I\) 有 \(q/(1+\tau q)=\chi/[1+(1+\tau)\chi]\)，对应 E 方程的 \(\beta_{\rm eff}=1+\tau\)。从场未知量出发则更直接，取独立 \(d=\varepsilon_r e\) 和 \(P=q d=\chi e\)，有 \(d-B-(I+\mathcal G)q d=e-B-\mathcal G\chi e\)，连未加权的场残差也逐项相同。需要区分独立通量 \(d\) 和由任意试探电流生成的 \(d_P\)，二者只在满足状态方程时相等。

若 E 法的场空间为 \(e_0+V\gamma\)，D 法取 \(\varepsilon_r e_0+\varepsilon_r V\gamma\)，流过的物理电流、所有端口和全波材料目标逐项相等。空间内积按 \((M_{\varepsilon_r}^{-1})^*W_E M_{\varepsilon_r}^{-1}\) 运输。比较电流残差 \(r_E\) 和 \(r_D\) 时，要复现原度量应取 \(W_D=M_{\varepsilon_r}^*W_E M_{\varepsilon_r}\)。也可像本轮那样所有方法直接共用 \(P=P_{\rm det}+U\gamma\)，以未改权的 \(r_1\) 为双方主对照。若把 \(q\) 用作材料坐标，正则、盒约束和步长也要随 \(\chi=q/(1-q)\) 运输，\(d\chi/dq=\varepsilon_r^2\)。空气处映射 \(d\mapsto P\) 有核，保留共同物理电流空间或共同场空间即可避免丢失自由度。在同一坐标下使用相同候选和选择规则可得到相同极小值；要比较逐步轨迹，还需运输梯度度量、方向历史和停机量。有限精度和独立线搜索可能放大舍入差。

## \(\beta\) 何时能使固定点收缩

每个固定材料的电流 Picard 误差满足 \(e^{j+1}=T_\beta e^j\)，其中

\[
 T_\beta=M_{\chi/(1+\beta\chi)}(\mathcal G+\beta I).
\]

场写法 \((\mathcal G+\beta I)M_{\chi/(1+\beta\chi)}\) 的非零本征值相同。有限维时，所有初值的线性迭代均收敛当且仅当 \(\rho(T_\beta)<1\)。欧氏范数一步严格收缩要求 \(\|T_\beta\|_2<1\)。非正规矩阵可在若干步内放大误差。定范数足够条件为 \(\|M_{\chi/(1+\beta\chi)}\|\,\|\mathcal G+\beta I\|<1\)。另一个常见的界 \(|\beta\chi/(1+\beta\chi)|<1\) 仅等价于 \(\operatorname{Re}(\beta\chi)>-1/2\)，并未涉及 \(\mathcal G\)。局部材料映射 \(q'(\chi)=(1+\chi)^{-2}\) 在背景 \(\chi=0\) 处为一。

**可判定的 \(\beta\) 区间。** 对本轮实正对比度，只留 \(\chi>0\) 的活跃体元，令 \(A=M_{1/\chi}-G_{AA}\)，\(D_\beta=M_{\chi/(1+\beta\chi)}\)，则 \(T_{\beta,AA}=I-D_\beta A\)。空气电流一次迭代后为零。设 \(D_\beta\) 最小、最大特征值为 \(d_{\min},d_{\max}\)。在 \(\|x\|_{D_\beta^{-1}}^2=x^*D_\beta^{-1}x\) 中，

\[
 \|(I-D_\beta A)x\|_{D_\beta^{-1}}^2
  =\|x\|_{D_\beta^{-1}}^2-2\operatorname{Re}(x^*Ax)+(Ax)^*D_\beta(Ax).
\]

因此 \(A+A^*-A^*D_\beta A\succ0\) 是该范数下的充要矩阵检验。若 \((A+A^*)/2\succeq aI,\ a>0,\ \|A\|_2\le L\)，则任何 \(\beta\ge0\) 满足 \(\beta>L^2/(2a)-1/\chi_{\max}\) 时，收缩因子平方至多 \(1-d_{\min}(2a-d_{\max}L^2)<1\)。有耗或符号变化材料需要重新检验适当的正定度量。该条件也可能对可解的高反应性材料不给出证书。

**反例。** 常材料 \(\chi>0\) 的单个 Green 模态 \(\mathcal G v=\lambda v\) 上，\(t_\beta=\chi(\lambda+\beta)/(1+\beta\chi)\)。纵向模态 \(\lambda=-1\) 在 \(\beta=1\) 被精确消去。对横向模态 \(\chi\operatorname{Re}\lambda\ge1\)，任何实 \(\beta\ge0\) 都有 \(|t_\beta|\ge1\)。例如周期均匀 Maxwell 的横向 Fourier 模态 \(|\xi|^2=3k_b^2\) 给出 \(\lambda=1/2\)，取 \(\chi=3\) 时原模态可逆，而固定点特征值恒大于一。对实 \(\chi\)，精确的逐模不等式为 \(\chi^2|\lambda|^2-1+2\beta\chi(\chi\operatorname{Re}\lambda-1)<0\)。不均匀材料的乘法与纵、横投影不交换，需使用整个矩阵或上述充分条件。

**同一开放域逆算子的实数值。** 从离线参考材料读两件闭壳，采用盲反演同一 \(24^2\) 等面积圆自项与非周期 dyadic。在 1152 个电流自由度中，真空行恒零，两个活跃主块分别为 206、218 阶。用 LAPACK 求主块全部本征值，用所有列求完整算子的最大奇异值。以下每格为 \(\rho(T_\beta)\;/\;\|T_\beta\|_2\)。

|固定材料| \(\beta=0\) | \(\beta=0.5\) | \(\beta=1\) | \(\beta=6\) |
|---|---:|---:|---:|---:|
|dfi26-001，\(\max\varepsilon_r=3\)|2.339 / 5.030|1.155 / 2.595|0.916 / 1.810|0.965 / 1.018|
|dfi26-004，\(\max\varepsilon_r=8\)|8.219 / 17.521|1.792 / 4.103|1.282 / 2.389|1.026 / 1.098|

弱壳在 \(\beta=1\) 渐近收敛，同时存在一步被放大的电流方向。强壳有七个 \(\beta=1\) 特征值位于单位圆外，尽管 \(\max q=0.875\)。显式行与程序 FFT 对随机电流相差至多 \(4.44\times10^{-16}\)，领先本征对相对残差至多 \(3.21\times10^{-15}\)。这些结果属于指定网格、两幅已知材料上的浮点计算。逐源 PR、材料更新和原频候选选择另外定义了逆问题的迭代，表中的谱半径只裁决该固定材料 Picard 分裂。 [原始谱与本征残差](picard_spectrum.json) · [复算程序](picard_spectrum.py)

## 开放域的面通量离散

**自项。** 对圆形或球形排除体，\(\mathcal G P\) 包含 \(-IP/m\)，\(m=2\) 或 \(3\)，还包含核的主值和弱奇异动态体积分。排除体形状变化时，局部去极化张量与相应主值必须配套改变。对各向对称单元有 \(\operatorname{tr}[(k_b^2 I+\nabla\nabla)g_k]=(m-1)k_b^2 g_k-\delta\)。二维等面积圆半径 \(a\) 处对常量极化的逐分量自作用为 \(i\pi k_ba H_1^{(1)}(k_ba)/4-1\)，静态极限为 \(-1/2\)。三维球为 \(-1/3+(2/3)[e^{ik_ba}(1-ik_ba)-1]\)。历史 Track D2 源码采用三维胞心 DDA，对角为 \(-1/3+i k_b^3h^3/(6\pi)\)，省略了有限单元动态实部等项。其端口互易与留出审计有自己的适用范围。 [源域 Green 自项的原始研究](https://www.nist.gov/publications/electric-dyadic-greens-functions-source-region) · [Track D2 三维物理合同](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_large_scale_20261130/track_D/sub2_interleaved_hardware/vector/)

**实际实现的相容离散。** 每个定向面存 \(d_f=\int_f d\cdot n_f\)。矩形或立方体内以最低阶 Raviart–Thomas 场重构，某分量沿其自身坐标线性变化。矩阵 \(R_f\) 将共享的面通量除以面积，复制到相邻单元的局部法向迹。分片常数介质上 \(p=qR_fd\) 在每个单元单独计算，允许两侧 \(P_n\) 跳变并显式保留该束缚电荷；\(E_n=(R_fd)/\varepsilon_r\) 同理。外边界保留开放通量自由度。

在三维沿每条共享有向边计算 \(\int_e (\operatorname{curl} S_k p)\cdot dl\)，在二维取各顶点的标量 \((\operatorname{curl} S_k p)_z\)。矩阵 \(C_h\) 将四边环量或两个端点的势差加成面的散射通量。设 \(A_h\) 为上述边或顶点矩矩阵，\(H_h=C_hA_h\)，\(B_h\) 为约定正负方向的面到单元求和矩阵。每条边在闭合表面的边界中出现两次并反向抵消，故整数矩阵 \(B_hC_h=0\)。单元体积除回去即可得到散度。只需积分 \(\nabla g_k\)，其 \(r^{1-m}\) 奇性对体积可积；程序把与观测点接触的单元切到以该点为角的子盒，再用 Duffy 变换。强奇异导数的接触项由 \(I+\mathcal G=\operatorname{curl}\operatorname{curl}S_k\) 与 Stokes 一并计入。

\[
 d=b+H_hp,\qquad p=M_qR_fd,\qquad
 G_{\rm br}=R_fH_h-I,\quad p=M_\chi(R_fb+G_{\rm br}p).
\]

因此 \(B_hd=B_hb\) 在每个单元成立。对任意独立试探 \(p\)，电流残差 \(p-M_qR_f(b+H_hp)=M_{1/\varepsilon_r}[p-M_\chi(R_fb+G_{\rm br}p)]\)。反过来，给定任一电流根，取 \(d=b+H_hp\) 即得通量根；给定通量根，取 \(p=M_qR_fd\) 即得同一电流，空气单元同样成立。这个离散复现了电荷恒等式以及选定面上的法向本构跃变。切向 E 的精度、曲界面的几何逼近和网格收敛需要各自的数值检验。

|开放域平板测试，两侧介电常数分别为 1 和 5|二维 \(4^2\) 单元|三维 \(2^3\) 单元|
|---|---:|---:|
|共享通量面数 / 破开极化自由度|40 / 64|36 / 48|
|\(\max\lvert B_hC_h\rvert\)，整数运算|0|0|
|\(\lVert B_hd\rVert/\lVert d\rVert\)|\(2.56\times10^{-16}\)|\(1.14\times10^{-16}\)|
|独立解 E、D 方程的电流相对差|\(9.44\times10^{-16}\)|\(6.88\times10^{-16}\)|
|\(\lVert[\varepsilon_r E_n]\rVert/\lVert\varepsilon^-_r E_n^-\rVert\)|\(3.04\times10^{-15}\)|\(7.27\times10^{-16}\)|
|\(\lVert[E_n]\rVert/\lVert\varepsilon^-_r E_n^-\rVert\)|0.8|0.8|
|一处远离源单元的面通量与直接 dyadic 积分之差|\(9.85\times10^{-16}\)|\(2.63\times10^{-9}\)|
|提高积分阶数后整张 \(H_h\) 的相对变化|\(1.34\times10^{-5}\)，4→8 阶|\(1.29\times10^{-2}\)，3→6 阶|

入射为沿 \(+y\) 传播、\(x\) 极化的平面波，\(k_b L=2.3\)。三维近矩阵元仍有可见积分误差；机器精度守恒只来自离散拓扑。这里没有使用 Track D2 材料或对三维成像评分。 [面通量实现](compatible_flux_audit.py) · [原始核验及积分误差](compatible_flux_audit.json)

## 盲反演实际改变了什么

相容面通量原型、生成观测的独立 \(H_z\) 有限体积算子、盲逆算子的胞心矢量 DDA 是三套明确可辨的离散。盲对照共享胞心 \(P\)、同一开放域 Green、相同电流仿射空间和材料盒。唯一专为 D 臂加入的项是作用在 \(r_1\) 上的固定度量

\[
 W=s(I+L_h),\qquad s=\frac{1}{1+(N^2-1)/(2N^2)},\qquad
 r_1^*Wr_1=s\{\|r_1\|^2+\|L_hr_1\|^2\}.
\]

其中 \(L_h\) 是 \(N\times N\) 原网格的周期前向差分梯度正交投影，非零频率由 \(v_j=e^{i\xi_jh}-1\) 形成 \(vv^*/(v^*v)\)，零频置零。其秩为 \(N^2-1\)，\(\operatorname{tr}W=2N^2\)，\(sI\preceq W\preceq 2sI\)。它正定，因此保留相同精确 Maxwell 零点；有噪声、有限子空间或提前停机时，纵向与横向误差的取舍会变。该周期投影含计算盒边界效应。物理本构通量差 \(d_P-\varepsilon_r E_P=r_E\)，本次实际加权的是 \(r_1=r_E/\varepsilon_r\)。对已经满足原方程的 \(d_P\) 再加连续散度惩罚，在精确连续算子下恒为零。横向残差上增加同样的权重、或采用相容面元后再做同空间对照，分别能检验方向选择和离散几何的贡献。 [盲算法与各臂合同](METHODS_ZH.md) · [投影、迹归一和材料导数](invert_online.py)

另一个可严格分析的正演分裂可从全空间 Helmholtz 纵向正交投影 \(\Pi_L\) 构造。其符号下 \(\widehat{\mathcal G}=-\Pi_L+k_b^2(|\xi|^2-k_b^2-i0)^{-1}(I-\Pi_L)\)。在有限散射域取零延拓 \(E_0\) 及限制 \(R_0\)，则 \(Q=R_0\Pi_LE_0\) 满足 \(0\preceq Q\preceq I\)，一般有 \(Q^2\ne Q\)。写 \(K=\mathcal G+Q,\ C=M_{\sqrt\chi},\ U=I+CQC\)。在正活跃材料上取 \(p=Cx\)，原方程成为 \(Ux=CB+CKCx\)。先解静电纵向块后迭代其余项，在 \(U\) 能量范数中的充分收缩条件为 \(\|U^{-1/2}CKCU^{-1/2}\|_2<1\)。这是保持物理零点的另一种定材料预条件；此次盲优化实际采用上一段的固定 \(W\)。开放辐射壳附近的横向传播、接近共振和求解 \(U\) 的费用均会影响这种分裂。

## 适用边界与裁决口径

- 平面内 TE、电性各向同性实正介质是这次盲反演的合同。全三维场使用相同矢量恒等式。各向异性需用张量 \(I-\varepsilon_r^{-1}\) 和材料质量矩阵，有磁性对比需另加磁极化项，有自由面电荷则施加相应非零通量跳跃。
- 当 \(\varepsilon_r\) 接近零、\(1+\beta\chi\) 接近零、介质改变符号或共振导致近奇异时，本构缩放、正定证明或本征估计会失效。复介质中 \(|1-1/\varepsilon_r|<1\) 当且仅当 \(\operatorname{Re}\varepsilon_r>1/2\)，并不能代替全算子条件。
- 归一化残差的改权可以移动带噪、有限子空间的最优点，原物理重算后仍应检验其材料和端口。源接收孔径和不适定性限定可恢复信息。是否改善强体界面和封闭腔由独立材料的配对、固定实际预算、界面与核心腔误差以及未见复端口共同判读。二维和三维的正演守恒核验不能代替这一比较。

在仓库根目录，用含 NumPy、SciPy 的 Python 重放两个独立核验。谱程序只读取指定两幅离线参考介电图。

~~~sh
python research/d_cie_flux_inversion_20261201/compatible_flux_audit.py
python research/d_cie_flux_inversion_20261201/picard_spectrum.py
~~~
