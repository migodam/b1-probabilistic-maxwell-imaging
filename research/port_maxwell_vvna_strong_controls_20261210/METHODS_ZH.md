# 三态寄生端口的局部似然与无源约束

四个活动端口做 20 次互易复数测量。每个码有 10 个独立上三角复数读数，合计 400 个实分量。12 端全互易网络有 78 个复数坐标，也就是 156 个实参数。设第 \(k\) 码的端接反射为 \(\Gamma_k\)。

\[
f_k(S)=S_{AA}+S_{AB}(I-\Gamma_k S_{BB})^{-1}\Gamma_k S_{BA},\qquad
T_k=\begin{bmatrix} I\\ (I-\Gamma_k S_{BB})^{-1}\Gamma_k S_{BA}\end{bmatrix},\qquad
df_k=T_k^T(dS)T_k.
\]

上式按活动端和隐藏端的块顺序排列。活动端符号固定为正的对角符号矩阵 \(D\) 与对角端接交换，因而 \(f_k(DSD)=f_k(S)\)。在线从 256 个隐藏符号组合中沿用父轮名义空场锚定，第二阶段使用同一端口相位基准。离线另算允许符号变化的最小全 \(S\) 误差。符号是离散的，SVD 判断的是切空间中的连续弱方向。20 码的局部满秩描述给定终点附近的观测信息。Virtual VNA 的三态构造和符号歧义见原文与父轮数学核验。 [del Hougne 原文](https://arxiv.org/abs/2403.08074) · [父轮数学核验](../port_maxwell_highq_parasitic_20261209/theory.html)

## 第一阶段的无源保证

\[
Y=LL^T+\epsilon I+iB,\qquad B=B^T\in\mathbb{R}^{12\times12},\qquad
Q=(I+Y)^{-1},\quad S=2Q-I,\quad dS=-2Q(dY)Q.
\]

实下三角 \(L\) 由空场逆 Cayley 的实部 Cholesky 初始化。两段空场岭继续使用原 \(S\) 上三角坐标，标准差先为 \(0.06/4\)，再为 \(0.06\)。取 \(\epsilon=10^{-12}\) 以尽量保持原空场映射，并记录初值差。\(Y\) 对称，\(I+Y\) 严格增生且可逆。功率守恒矩阵

\[
I-S^\dagger S=4Q^\dagger(LL^T+\epsilon I)Q\succ0
\]

因而严格正定。每个迭代试点都由该参数图生成。隐藏符号的酉相似变换保留奇异值。协方差在输出的物理复 \(S\) 坐标里计算。

## Fisher 白化与目标尺度

原波残差 \(r(S)\) 按实部、虚部相同的分量标准差除权，同一个互易量仅取一次。每格 \(\sigma^2=\sigma_\mathrm{thermal}^2+\sigma_\mathrm{model}^2\) 来自父合同。Cov 使用相同权重的 Jacobian \(J=U\operatorname{diag}(s)V^T\)，得到 \(F=J^TJ\)。这是既定测量似然在给定网络处的 Fisher 信息。地板模型给出跨网格误差标度，固定开关容差和模型偏差仍可能关联。

在 \(s_i/s_1>\mathrm{rtol}\) 的子空间保留

\[
W=\operatorname{diag}(s_i)V_r^T,\qquad
\Sigma_S=V_r\operatorname{diag}(s_i^{-2})V_r^T,\qquad b=U_r^Tr(\hat S).
\]

实现与复算保存平方根因子，避免构造并求逆正规矩阵。令 \(d=\operatorname{pack}(S(X)-\hat S)\)。主比较的相对截断是 \(10^{-9}\)，锚点另做 \(10^{-3}\)。阻尼取 \(\delta=s_r^2\)，让保留协方差特征值成为 \(1/(s_i^2+\delta)\)，相应白化权重为 \(\sqrt{s_i^2+\delta}\)。剔除方向保持零权重。最弱保留方向的白化权重至多提高到 \(\sqrt2\) 倍。

|方法|Stage 1|Stage 2 数据项|
|---|---|---|
|归档 `vvna_free`|自由互易 \(S\)|\(\|b+Wd\|^2\)|
|`vvna_passive`|无源互易 \(S\)|\(\|b+Wd\|^2\)|
|`vvna_cov`|同归档自由 \(S\)|\(\|Wd\|^2\)|
|`vvna_passive_cov`|同无源 \(S\)|\(\|Wd\|^2\)|
|`vvna_free_ols` / `vvna_passive_ols`|分别自由、无源|\(\alpha^2\|d\|^2\)|
|`pm_one_stage`|全波材料参数|\(\|r(S(X))\|^2\)|

无权对照用空场 \(\alpha=\|J_{\rm blank}\|_F/\sqrt{156}\) 将方向精度统一为一个与观测尺度一致的标量。白化方法的数据平方和与直接法同用实分量 \(\sigma\)，乘数为 1。全部保留原材料岭与一阶邻差。改变 \(\lambda\) 时两项惩罚同乘 \(\lambda\)，默认 1。留一选择使用五个训练母体的平均材料 Rel-L2，所留母体的材料和 H1/H2 不参与该次选择。另列全六件的事后网格最优作为敏感度读数。

归档的 \(\|b+Wd\|^2\) 和居中协方差 \(\|Wd\|^2\) 的实质区别是一阶项 \(2b^TWd\)。即使第一阶段在先验或约束下停止，原波残差梯度通常仍存在。精确似然的二阶曲率还包含残差乘观测二阶导数，越过局部范围后会出现更高阶项。直接反演按完整带载映射计算每次试步的原波。

## 局部近似和无源边界

令 \(S_t=\hat S+tD\)，对同一组原波计算精确 \(r(S_t)\)、线性化 \(r(\hat S)+tJd\) 和平方误差。若 \(G=I-\Gamma_kS_{BB}\)，则 \(\dot T_{k,B}=G^{-1}\Gamma_k(D_{BA}+D_{BB}T_{k,B})\)，方向二阶导数为 \(2T_k^TD\dot T_k\)。白化半平方误差的曲率含 \(\|Jd\|^2+r^Tr''\)。实数据剖面可量化曲率、去线性项后正负向的不对称和可行区间。噪声抽样分布需要独立重复采集来鉴别。

对接近 1 的奇异值组，检查 \(\operatorname{Herm}(U_\mathrm{near}^\dagger D V_\mathrm{near})\) 的特征值。实际可行性取 \(S_t\) 的直接奇异值。相同盒约束下的无惩罚全矩阵 Frobenius 拟合给出找到的最近 Maxwell \(S(X)\) 距离上界。在该点按自由材料变量的切线分解法向残差，并审计材料上下界的梯度符号。
