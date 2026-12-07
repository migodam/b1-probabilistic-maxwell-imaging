# 二维 TE 与三维全矢量的原波反演

[全解耦定理与阻值选型](index.html) · [预注册实验规程](design.html)

## 1. 物理方程、退极化与法向通量

取 \(e^{-i\omega t}\)，磁性背景已知，材料未知量为 \(\epsilon\)。设 \(\mathcal L_b=\nabla\times\mu_b^{-1}\nabla\times-\omega^2\epsilon_b\)，\(G=i\omega\mathcal L_b^{-1}\) 采用同一开放或 PEC 边界。固定端口电流的背景电场为 \(B\)。对极化电流 \(J=XE\)，\(X=-i\omega(\epsilon-\epsilon_b)\)，有
\[
E=B+GJ,\qquad (I-XG)J=XB,\qquad Z=Z_b+CJ.
\]
在内部均匀各向同性背景中，\(G=i\omega\mu_b(I+k_b^{-2}\nabla\nabla)g_d\)，\(k_b^2=\omega^2\mu_b\epsilon_b\)。三维 \(g_3=e^{ik_b r}/(4\pi r)\)，二维 \(g_2=iH_0^{(1)}(k_b r)/4\)。取以源点为中心的任意固定排除形状 \(V\)，分布 Hessian 为
\[
\nabla\nabla g_d=\mathrm{PV}_V(\nabla\nabla g_d)-L_V\delta,\qquad
(L_V)_{ij}=-\int_{\partial V}\partial_i g_{\rm sing}\,n_j\,dS.
\]
其中 \(g_{\rm sing}\) 是拉普拉斯基本解的奇异部分。圆／球取 \(L_V=I/d\)。因此作用在介电极化密度 \(\mathcal P=(\epsilon-\epsilon_b)E\) 上的局部项是 \(-L_V\mathcal P/\epsilon_b\)。改变排除形状要同时改变主值积分。FFT 实现可直接对应完整分布乘子 \(\epsilon_b^{-1}(k_b^2 I-qq^T)/(|q|^2-k_b^2)\) 并取正确的辐射极限。纵向特征值为 \(-1/\epsilon_b\)。若用格元积分，独立对近邻作高阶积分，用同一排除体的主值和局部项加和。谱乘子与显式自项只计一次。空腔图像、非均匀背景的正则部分仍由实际绿算子给出。 [Yaghjian 源区并矢格林函数](https://www.nist.gov/publications/electric-dyadic-greens-functions-source-region)

二维 TE 需要 \(z\)-不变且电、磁参数及馈模保留 TE 子空间。令 \(R_\perp=\left[\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right]\)，\(J_e\) 为外加平面电流，\(\eta=\epsilon_{\parallel}^{-1}\) 为平面 \(2\times2\) 张量的逆。由 Maxwell 方程得到
\[
D=\frac{i}{\omega}(R_\perp\nabla H_z-J_e),\qquad E=\eta D,\qquad
-\nabla\cdot(R_\perp^T\eta R_\perp\nabla H_z)-\omega^2\mu_zH_z
=\nabla\cdot(R_\perp\eta J_e).
\]
无自由面电荷或面电流时，\(D_n\) 与切向 \(E\) 连续。\(D_n\) 中的 \(n^T R_\perp\nabla H_z\) 是 \(H_z\) 的切向导数。保守 \(H_z\) FVM 用同一面通量和材料界面积分，离散法向 \(D\) 在面上单值，PEC 壁以切向 \(E\) 为零给自然边界。各向异性时 \(R_\perp^T\eta R_\perp\) 要以一致的张量通量离散。三维可用独立 Yee 或 RT/SWG 离散核对通量。共址分量谱格则使用精确纵向符号及一致的近格积分。若以 \(D\) 为未知量，必须同步变换离散右端、端口泛函和质量矩阵。只更名变量仍保留原离散误差。用 \(H_z\) 方程直接求导时，若端口源或读出亦含 \(\eta\)，这些依赖也须微分。本文的切线通过同一个 Maxwell 反应泛函获得。

## 2. 精确材料切线与复共轭伴随

设 \(M\) 为未共轭的体反应配对质量矩阵，以实基函数写成 \(M=M^T\)。介质互易要求 \(\epsilon^T=\epsilon,\ \mu^T=\mu\)。含磁电耦合时还须满足所用本构方程下的 Onsager 互易条件。材料可有损且各向异性，端口发收须采用同一互易功归一，边界和数值离散也须互易。离散条件为
\[
MG=G^TM,\quad MX=X^TM,\quad C=\kappa B^TM .
\]
\(\kappa=-1\) 对应本文的流入端口电流和开路反应电压。若以不同的场单位或电流对比度定义，\(\kappa\) 随配对改变。复各向异性一般满足转置互易，Hermitian 条件通常随损耗破坏。 [Lorentz 与 Onsager 互易](https://arxiv.org/abs/2001.04848)

由 \(E=(I-GX)^{-1}B\) 及 \(M\)-互易有
\[
C(I-XG)^{-1}=\kappa E^TM,\qquad
dZ(c)[\dot c]=\kappa E^TM\,dX(c)[\dot c]\,E.
\]
证明是先由原态微分得到 \((I-XG)\dot J=\dot X E\)，再转置 \(I-GX\) 并利用 \(M\)。这是同一状态全部端口场列的复双线性重叠。对固定支持的张量材料，单元贡献为 \(\kappa \int E_i^T[-i\omega\,d\epsilon(\dot c)]E_j\,dV\)。如果形状坐标同时改变网格、端口源、核或背景，则还须微分这些算子。直接相乘不能给一般形状 Hessian。损耗与实虚材料参数均可按实参数 \(\dot c\) 做 JVP。

对实目标函数，定义余切 \(Q_Z\) 使 \(d\ell=\Re\operatorname{tr}(Q_Z^H dZ)\)。例如从上三角抽样回填时，把非对角余切均分到互易的两个元素。解析梯度使用 Hermitian 回传
\[
(I-XG)^H\Lambda=C^H Q_Z,\qquad
d\ell=\Re\operatorname{tr}[\Lambda^H\,dX\,E].
\]
互易时 \(\Lambda=\bar\kappa M^H\bar E Q_Z\)，可从正演列得到，无需额外状态解。若材料受偏置失去互易、数值核不对称，或接收模与发射模没有相同反应配对，则采用上式显式伴随。非互易时也需将端口原波校准模型改为相应可辨的双侧模型。允许有损的互易 PML，前提是同一离散配对仍通过转置检验。 

设原态残差 \(r=XB-(I-XG)\widetilde J\)，场误差满足 \(\|\widetilde E-E\|\le\|G\|\,\|(I-XG)^{-1}\|\,\|r\|\)。相应切线误差至多
\[
|\kappa|\|M\|\,\|dX\|\,
  \|\widetilde E-E\|_F(\|\widetilde E\|_2+\|E\|_2).
\]
还应传播 \((Q+D)^{-1}\) 等电路病态因素。真实残差与两个更紧容差的步长扫描一起报告。在实际材料点用中心差分对 JVP，用 \(\langle u,Jv\rangle_{\mathbb R}=\langle J^\ast u,v\rangle_{\mathbb R}\) 对 GLS 后的 VJP。移位有耗 Helmholtz 或 VIE 一般不满足 Hermitian 正定性。用复 GMRES 或 BiCGSTAB。只有明确的正定系统才用 CG。若选择正规方程，记录两次算子作用及条件数平方的代价。

## 3. 同时加载的电路与解析 Jacobian

一个频点先求裸端口 \(Z(c)\)。已知隐藏端接可先用相同材料 \(U=Z^{-1}\) 的 Schur 补消去，此时串联端口只定义在消元后可达的参考面。若加载涉及隐藏端口，先接该负载再消去。用 \(L_{d,j}\) 表示裸面上的桥，\(S_{d,j}\) 表示深位串联，\(L_{m,j}\) 表示中间节点上的已知并联，\(S_{m,j}\) 表示近端串联，\(L_{a,j}\) 表示并联标定面上的输入。尾部 \(Y_{\rm tail}\) 在中间节点。原波各态精确为
\[
\begin{aligned}
H_{d,j}&=\mathcal T_{S_{d,j}}(U+L_{d,j}),\\
H_{m,j}&=\mathcal T_{S_{m,j}}(H_{d,j}+Y_{\rm tail}+L_{m,j}),\\
D_j&=L_{a,j}+H_{m,j}-U-Y_{\rm tail},\\
W_j&=A+K(Q+D_j)^{-1}K^T .
\end{aligned}
\]
纯锚定状态 \(D_j=L_j\)。同参考面的纯并联桥也可用于校准符号及漂移检查，在已经固定 \(\Psi_t\) 的相对坐标中没有材料切线。将材料观测桥置于串联元件之后，或改隐藏端接，才得到一般随裸 \(Z\) 变化的相对读出。近端、深位、并联补偿、串联后的跨极化桥都由同一式取不同 \(S,L\)。前置对照把串联作用到 \(P_t+U+Y_{\rm tail}\) 并减去原零态，此时剖面参数包含 \(P_t\) 的可行扰动。若桥跨越两个不同物理节点，可直接装配互易节点导纳并做 Schur 消元，按同一逆、乘积规则微分。

计算 \(\dot U=-U\dot ZU\)。固定 \(S\) 时，
\[
d\mathcal T_S(H)[\dot H]=(I+HS)^{-1}\dot H(I+SH)^{-1}.
\]
若 \(S\) 也随参数变，另加 \(-\mathcal T_S(H)\dot S\,\mathcal T_S(H)\)。对 \(H=\left[\begin{smallmatrix}A_0&B_0\\C_0&D_0\end{smallmatrix}\right]\)，隐藏端 Schur 切线为 \([I,-B_0D_0^{-1}]\,\dot H\,\binom{I}{-D_0^{-1}C_0}\)。若设 \(F_j=(Q+D_j)^{-1}\)，最后得到
\[
\dot W_j=\dot A+\dot K F_jK^T+K F_j\dot K^T
           -K F_j(\dot Q+\dot D_j)F_jK^T .
\]
GLS 可使用完整接收协方差与真正测得的五个复负载矩阵。主比较中，锚定拟合使用接收协方差，材料反演可固定图表，用共同接收噪声计分。在联合原波拟合中，校准变量与材料共同进入数据项，\(\eta\) 可在端口维度剖面。共同图表的噪声只记一次。将锚定协方差传播到材料优化作为单独对照，依据独立留出比较，旧三维结果已显示无条件启用这一权重可能恶化预测。 [2026-12-06 配对结果](../port_maxwell_inversion_bench_20261206/index.html)

复反向规则由实目标中的 Hermitian 内积确定。若 \(\dot W=L_1\dot D R_1\)，其余切为 \(Q_D=L_1^H Q_W R_1^H\)。沿电路逐节点回传可得 \(Q_Z\)，之后用第 2 节公式求材料梯度。对 \(dX\) 局部参数，按格元累积 \(E\) 与口矩阵的块收缩，无需生成体域稠密 Jacobian。

## 4. 材料可辨识、弱方向与真正的新激发

对全部串联方向张满和完整复波的情形，已知图表的导数核精确等于 \(\ker J_Z\)。未知图表用共同变量剖面时，五个校准态对裸材料的切线为零，而其对图表参数的局部切线满列秩。因此零残差方向先要求图表扰动为零，再要求 \(J_Z\dot c=0\)。尾部自由、欠秩深位加载、接收掩码或标量读出会使这一等号不再自动成立。在不改变原孔径和频率时，同一加载网络的任意原波只依赖 \(Z(c)\)，不会解除裸端口本来不可见的材料方向。若原来只记同极化元素，新增跨极化观测可补回丢掉的数据。完整双极化波矩阵内的任意线性极化旋转只重排已有模式。第二频率、独立位置或原来未发收的空间模式才有机会缩小零空间。多个配置的共同零空间为各自材料观测核的交集。 \(n\) 口完整互易复阻抗每频率至多有 \(n(n+1)\) 个独立实坐标。实验中三维八口两频率的上界为 144，低于体素材料自由度，因此同时报告低维可辨方向和带正则化的材料恢复。

令 \(M_f=\Sigma_f^{-1/2}J_f V\)，\(N_f=\Sigma_f^{-1/2}J_{\eta,f}\)，\(V\) 是固定的材料子空间，\(P_f=N_f N_f^\dagger\)。剖面 Fisher 为 \(F_f=M_f^T(I-P_f)M_f\)。留出方向用相应 \(H=J_h V\) 或预先固定的留出白化。结构弱方向指标取
\[
g(v)=\frac{\|H v\|}{\|(I-P_f)M_f v\|},\qquad
g_{\max}^2=\lambda_{\max}(H^T H,F_f).
\]
若 \(F_f\) 的核中有非零留出响应，按定义记为无界。比较等采集时间的单频和双频时，先用同一单频合法起点求弱方向，再固定它评分，同时报告全子空间最坏比。新增频率若分走原有积分时长，未保证每个方向的信息都增加。未见频率保持另一个频点，并以同一冻结材料重解。与上轮 22.97 倍比较时另报同一全向量范数的比例，避免把材料坐标、时间或波白化差异当成改进。

## 5. 一次全波块求解与速度模型

在固定 \((c,\omega,B)\) 上，计算 \(A_c=I-XG\) 后求解一次多右端块 \(A_cJ=XB\)，得到全部端口电流列和 \(Z\)。这里一次是一个公共算子、一组独立右端。顺序调用迭代器时仍是逐列求解，不能把多端口计成一个标量右端。若要精确更换隐藏端接，公共开路矩阵须含能产生电流的所有物理模式。本验证的二维、三维分别需至多 8、12 个物理 RHS，实际测量激励为 6、8 个。把固定隐藏端接嵌入 \(G\) 时，改端接须另做已验证的低秩更新或重解。所有不同的电子加载先在小电路求出端口电流系数 \(i_j\)，内部电场直接为 \(E\,i_j\)。由 \(v=Z_b i+CJ\) 和 \(E=Bi+G_{\rm oc}J\) 消去 \(i\) 即得 \(E=BU_b v+(G_{\rm oc}-BU_b C)J\)。电子端接的端口反馈由 \(i_j\) 的小网络求解给出，直接用 \(G_{\rm oc}\) 的电流驱动块时只计一次反馈。若改变天线结构、介质或频率，重用条件失效。若只换固定全模式空间内的线性组合，仍可沿用原块。

设 \(C_\omega^{\rm blk}(r)\) 为 \(r\) 个独立驱动列的一次状态块代价（包含构造、分解或各次 FFT），\(C_Z\) 为端口收缩，\(C_{\rm small,j}\) 为小网络和波映射，\(C_{\rm tan}\) 为共享场收缩，\(C_{\rm GLS}\) 为锚定及小维统计优化。每次材料试步
\[
T_{\rm reuse}=C_\omega^{\rm blk}(r)+C_Z+
 C_{\rm tan}+C_{\rm GLS}+\sum_{j=1}^{L}C_{\rm small,j}.
\]
逐加载全波基线的分子为 \(\sum_{j=1}^{L_{\rm EM}}[C_{\omega,j}^{\rm blk}(r_j)+C_{Z,j}+C_{{\rm tan},j}+C_{{\rm small},j}]+C_{\rm GLS}+\sum_{\rm electronic} C_{{\rm small},j}\)。速度比为两式相除。若逐状态求八组独立带载场且块成本相近，理想上限趋近 \(8\times\)。若基线已知五个锚定纯属电子校准，只对两档串联及一个串联后的混合桥重解，理想全波块数是 3 对 1。若桥只在并联标定面作为第 5 态，基线可能只重解两次。在求解条件数、右端数和小矩阵开销不同的情况下用实测计时。频率各需一块。同一材料的试步若被拒绝，也应计实际已付代价。旧报告的 \(6\times\) 是其对应六配置的实测值。

## 6. 实现顺序

    Offline, at each physical frequency
      Register finite port modes, field basis, mass matrix and measured loads.
      Assemble an independent fine reference and an inversion operator.
      Freeze eligible standards, phase labels, time per state and receiver covariance.
      Set nominal Z0 and the hardware-realizable compensation from legal inputs.

    Each acquisition with target stationary
      Read full raw anchor waves for the five actual parallel loads.
      Fit A, K, Q with measured-load reciprocal GLS; compare remaining sign choices.
      Read the two designated series states and the distinct mixed bridge.
      If testing the unknown tail separately, configure the two physical series planes.
      Withhold independent source/receiver, frequency and load readings.

    Each trial material and frequency
      Solve (I - X G) J = X B with the registered block of port currents.
      Form E = B + G J and Z = Zb + C J.
      Join Z to each known termination, series element and shunt in physical order.
      Predict all raw waves by small solves, then apply the measurement mask.
      Form the real residuals with the predetermined receiver whitening.
      Apply E-transpose times local material derivatives times E for dZ.
      Propagate through the circuit, the wave map and the receiver whitening.
      Apply the transpose of the real residual derivative in the Gauss–Newton step.
      If necessary profile common electronic parameters using only small solves.
      Accept or reject by actual raw-wave objective; count each evaluated material.

    After the selected material and both fit frequencies are fixed
      Independently re-solve held ports and the held frequency, and predict raw waves.
      Report field residuals, reciprocal defects, time and memory for each configuration.
      Score the paired continuous-material error against the independently generated target.

二维参考用守恒 \(H_z\) 通量和独立的电场谱反演。三维参考用 \(48^3\) 交错 Yee 和 \(64^3\) 细化，以 \(16^3/24^3\) 电场谱算子反演。开域 Mie 单独核验远场幅相。 [预注册实验规程](design.html)
