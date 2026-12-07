# Fourier–Local 与多源回收的使用条件

2026-12-08 · 固定离散 Maxwell 方程的预条件与执行口径

## 1. 标量右预条件的精确阴性对照

写 $M=I-XG$。均匀各向同性材料在精确活跃支撑上令 $X=xI$，$A_t=a_t I$。原方程右端和零初值的残差都在这个支撑中。对任意非零复数 $a_t$，

$$
\mathcal K_m(Ma_t^{-1},r_0)
  =\operatorname{span}\{r_0,a_t^{-1}Mr_0,\ldots,a_t^{-(m-1)}M^{m-1}r_0\}
  =\mathcal K_m(M,r_0).
$$

右预条件变量换回物理电流以后，也只给搜索空间一个可逆标量。原残差最小化的仿射空间、目标和每一步的最优残差完全相同。重启后的初始状态也相同，故可逐循环重复这个证明。空气是原方程的单位行。切线右端若在空气中不为零，或同一网格上的界面单元采用不同平均对比度，支撑条件改变，要另做控制。

## 2. 对称局部因子和卷积逆的误差分解

在活跃支撑上记离散 $G=g_0I+G_o$，$g_0$ 包含动态单元积分。取 $D=I-g_0 X$、$d_\mu=1-g_0\mu$、$T=(d_\mu D^{-1})^{1/2}$。设 $Z$ 为向周期填充网格的零延拓，$Z^H Z=I$，$D_p=I-ZZ^H$。原物理核满足 $G=Z^H C Z$，预条件可用 $C_\star=C$ 或预先声明的 Fourier 代理。定义

$$
R_\mu=(I-\mu C_\star)^{-1},\quad Q_\mu=Z^H R_\mu Z,\quad P^{-1}=TQ_\mu T.
$$

令 $H=TMT$、$M_\mu=I-\mu G$。$M P^{-1}$ 与 $HQ_\mu$ 通过 $T$ 相似。两条精确恒等式为

$$
\begin{aligned}
I-M_\mu Q_\mu
&=-\mu Z^H C_\star D_p R_\mu Z
   +\mu Z^H(C-C_\star)ZQ_\mu,\\
M_\mu-H
&=D^{-1}(X-\mu I)G_o+TX[G_o,T].
\end{aligned}
$$

第一式将 $Z Z^H=I-D_p$ 插入 $(I-\mu C_\star)R_\mu=I$。第二式用 $TDT=d_\mu I$、$T^2X-\mu I=D^{-1}(X-\mu I)$，并将 $T X G_o T$ 展开成 $T^2XG_o + TX[G_o,T]$。每项分别表示扩展空间返回、代理核差异、归一化材料波动和异质界面交换缺陷。令这四项乘上各自的 $Q_\mu$ 后的算子范数之和为 $\eta$，上下文中第一和第二项已在式内带有对应 $Q_\mu$ 或 $R_\mu$。则

$$
\begin{aligned}
&\operatorname{spec}(MP^{-1})\subset\{z:|z-1|\le\eta\},\\
&\|r_m\|_2 \le \min(1,\kappa_2(T)\eta^m)\|r_0\|_2
\end{aligned}
$$

对精确 GMRES 成立。后一式把 GMRES 允许的多项式 $(1-z)^m$ 带入相似坐标。对重启算法按循环应用，不把每轮的 $\kappa_2(T)$ 因子省去。没有数值范围分离或 $\eta<1$ 的条件时，谱点或有限探针不能保证实际 GMRES 降速。粗而严格的计算界可用逐频点的 $3\times3$ Frobenius 范数，以及 $\|[G_o,T]\|\le2\|G_o\|\inf_c\|T-cI\|$。空腔和材料界面会放大后两项，填充域多次穿越会放大第一项。闭合周期均匀模式且 $\mu=x$ 时 $T=I$，第一项没有裁剪，原卷积被逐 Fourier 模精确逆转，这时 $MP^{-1}=I$。

设 $s_R=\max_\xi\|(I-\mu\hat C_\star(\xi))^{-1}\|_F$，$s_C=\max_\xi\|\hat C_\star(\xi)\|_F$，$s_\Delta=\max_\xi\|\hat C(\xi)-\hat C_\star(\xi)\|_F$，$s_o=\max_\xi\|\hat C(\xi)-g_0 I\|_F$。对任意常数 $c$，可用无需大矩阵作用的充分条件

$$
\eta\;\le\; s_R\left[|\mu|(s_C+s_\Delta)+s_o\left(\max_j\frac{|\chi_j-\mu|}{|D_j|}+2\max_j|T_j\chi_j|\max_j|T_j-c|\right)\right].
$$

填充返回和代理误差可用 FFT 算子进一步收紧。即使只保留一个物理自由度，周期代理的均匀逆也会受到填充的反馈。取 $Z=(1,0)^T$、$C=C_\star=\left(\begin{smallmatrix}0&c_0\\c_0&0\end{smallmatrix}\right)$，则 $G=0$ 而 $Q=(1-\mu^2 c_0^2)^{-1}$。靠近周期极点时 $\|I-M_\mu Q\|$ 可以很大。真实三维周期符号 $\hat C(\xi)$ 的极化块随频率变化，$TQ_\mu T$ 一般有非零的胞间作用，因而均匀标量的 Krylov 不变性不适用。边界和材料起伏的实际大小决定谱聚类能否成立。

右预条件在线多 1 对三维 FFT。卷积逆通过六分量对称并矢的余子式和行列式逐频点预先得到。原问题空间的空气仍保持单位映射，切线允许在空气中有右端。原方程、终止条件和 FP64 审计公共算子都不引入人工耗散。

## 3. 无需大矩阵特征值的复参考

对活跃胞元的局部变化项，有明确的可重复选型目标

$$
J(\mu)=\sum_j\frac{|\chi_j-\mu|^2}{|1-g_0\chi_j|^2}.
$$

无约束最小值由权重 $w_j=|1-g_0\chi_j|^{-2}$ 的复数平均 $\mu_0$ 给出。取代理符号 $\operatorname{Im}_H\hat C_\star(\xi)$ 的行 Gershgorin 下界 $\ell$，要求逆对比中阻尼 $-\Im(1/\mu)\ge d=\max(0,\tau-\ell)$。对非零 $\mu$，

$$
\sigma_{\min}(\mu^{-1}I-\hat C_\star(\xi))\ge d+\ell\ge\tau.
$$

这个界来自 $\left|\operatorname{Im}\langle v,(\mu^{-1}I-\hat C_\star)v\rangle\right|\le\|v\|\|(\mu^{-1}I-\hat C_\star)v\|$。当 $d>0$，可行域是圆心 $i/(2d)$、半径 $1/(2d)$ 的圆盘。把 $\mu_0$ 正交投影到圆盘就得到上述目标下的**最优复参考**，包括满足安全余量所需的最少折损。它优化的是局部失配的解析代理，最快 GMRES 另由实际原残差和墙钟判断。$\mu=0$ 时直接回到局部 Jacobi。

离散周期符号可能欠被动，即使原始开放域的接触算子具有物理耗散符号。过于保守的圆盘会把 $\mu$ 压到很小。第二条支路以每个频点 $-\ell_\xi$ 的正部给代理的虚 Hermitian 部分加单位修正，不改物理 Green。式中的代理误差项需照常入账。实际选参考还比较 $\mu_0$、圆盘点、中间点和局部 Jacobi 的四源一阶原残差，并以小块逆 Frobenius 上界排除病态候选。所有试探卷积和代价保留。

### 按实际材料支撑构造卷积逆

设 $S=\{j:\chi_j\ne0\}$ 是当前已给材料的支撑，$C(d)$ 是原填充周期格上的并矢卷积核。用实际支撑内能出现的胞元对数给各位移加权

$$
w_S(d)=\frac{|S\cap(S-d)|}{|S|},\qquad C_S(d)=w_S(d)C(d).
$$

权重由指示函数的 FFT 自相关得到。填充侧长不小于 $2n-1$ 时，物理相对位移没有混叠。令 $\Phi_\xi$ 将三分量常向量映到 $S$ 上的归一化平面波 $|S|^{-1/2}e^{i\xi\cdot r}u$，直接数同一位移的胞元对即得

$$
\widehat C_S(\xi)=\Phi_\xi^H G_{SS}\Phi_\xi.
$$

由于 $\Phi_\xi^H\Phi_\xi=I$，这个三分量块也使 $\|G_{SS}\Phi_\xi-\Phi_\xi A\|_F$ 最小。$w_S(0)=1$ 保留原接触项。若原离散 $G_{SS}$ 被动，压缩块也被动。原核的有限胞元离散仍可产生很小的负虚部方向。逐模式将 $\operatorname{Im}_H\widehat C_S$ 的负特征值截零得到 $\widehat C_S^+$，这是对该 Hermitian 虚部的最近 Frobenius 被动修正。截零可改变代理的自项，原 VIE 的自项照原核复核。 [$3\times3$ 实现](fourier_local.py) · [循环预条件的已有工作](https://doi.org/10.1137/0909051) · [并矢体积分方程上的循环预条件](https://arxiv.org/abs/1903.09802)

在已给定的非零支撑，原电流方程左乘 $X^{-1}$ 后为 $(X^{-1}-G_{SS})J=X^{-1}b$。用同一个 $\Phi_\xi$ 压缩材料项，得到 $q_0 I$，其中 $q_0=|S|^{-1}\sum_{j\in S}1/\chi_j$。取 $a=\Re q_0$，选定逆块 Frobenius 上限 $L>\sqrt3$，令

$$
\beta=\max\!\left(-\Im q_0,\frac{\sqrt3|a|}{\sqrt{L^2-3}}\right),\qquad q=a-i\beta,\qquad \mu=1/q.
$$

对当前被动正介电对比度有 $a>0$。每个 $A_\xi=qI-\widehat C_S^+(\xi)$ 都满足 $\operatorname{Im}_H A_\xi\preceq-\beta I$，所以 $\sigma_{\min}(A_\xi)\ge\beta$，继而 $\|(I-\mu\widehat C_S^+)^{-1}\|_F\le\sqrt3|q|/\beta\le L$。同样由

$$
\operatorname{Im}_H(A_\xi^{-1})=-A_\xi^{-H}(\operatorname{Im}_H A_\xi)A_\xi^{-1}\succeq\frac{\beta}{\max_\eta\|A_\eta\|_2^2}I
$$

知归一化的 Fourier 逆压缩回支撑后仍非奇异，再乘左右局部因子仍可用作右预条件。这个证明给出的保障是逆块的稳定与预条件不丢解。原残差和实测费用决定是否节省迭代。此处沿用 $L=24$，只对迭代时实际已有的材料支撑使用权重。 [相同核壳、相同 81 源的机制对照](support_t4_replay.py)

## 4. 多源和材料更新的原方程回收

设物理坐标中的回收列为 $U$，同一材料的像 $C_U=M_X U$ 经薄 QR 已正交化，记 $\Pi=I-C_U C_U^H$。对任意原残差 $R$，先作

$$
J\gets J+U C_U^H R,\qquad R\gets\Pi R.
$$

此处每列精确下降 $||C_U^H r||_2^2$ 的残差能量。之后用真正的块 Arnoldi，从所有右端的秩判定 QR 建立共同搜索空间。每个新物理方向 $W=P^{-1}V$ 用 $W-U C_U^H M_XW$ 消掉旧像，因此修正后残差仍在投影空间内。若 $S$ 为已支付的物理搜索列，$K=M_X S$ 为已有算子像，谐波 Ritz 的小型问题为

$$
K^H K y=\theta K^H S y.
$$

这可在 CPU 小矩阵上做，选小模有限根后以物理搜索列重新形成回收方向，并再次秩化。这是 GCRO 投影与谐波 Ritz 重启在物理电流坐标中的实现。批处理独立 GMRES 是另一个对照，它不混合源子空间。

**固定频率和固定物理 Green 的材料步可以少算一次回收传播。** 在 Arnoldi 已算 $GW$ 时保留相应线性组合，并和 $U$ 一起保存 $F_U=GU$。投影要用 $GW-F_U C_U^H M_XW$，子空间重整用同一个右变换。下一材料步有精确关系

$$
M_{X+\Delta X}U=U-(X+\Delta X)F_U=M_XU-\Delta X F_U .
$$

它允许重做秩化、刷新 $C_U$ 和拒绝退化方向，且对这一批回收列不再调用 FFT。变频或背景、接收加载影响 $G$ 时重新计算。回收后的总体结果仍用原 Maxwell 残差验收。开辟子空间的成本、确定／丢弃的秩、真实节省的卷积和单卡墙钟都单列。相关的 RHS 往往可共享方向，正交化、预条件额外 FFT 和投影误差都计入支出。

同一接收端口的旧总场提供初值 $J_0=X' E_{X}$，其理论原残差是 $X'G(X'-X)E_X$。相近材料可以从这个初值继续解。材料完全一致时保留已验收的原电流和总场，直接用于新观测行的读取。跨材料的端口缓存和跨源的回收向量各自独立计费。

## 5. T4 和 Fresnel 对照的判据

- 每一内解都核验 $\|XF-(I-XG)J\|/\|XF\|\le10^{-5}$，从独立 FP64 原始谱核复算。竖向列总数与阴性保存，发射源和不同频率不计作独立样本。
- GPU 卷积分别记录常规、预条件和 CBS 扩展域批量。每批记录实际源列和 FFT 填充列。小矩阵分解、CPU 审计、模型建立与云上传分开，同时保留真正墙钟。相同残差没有达到的支路报告其实际相对误差和停因。
- 3D FFT-CIE-I 的完整材料更新和固定材料 CIE 更新各自有入口。只有后者和 Krylov 的内解同类。Fresnel 的 CIE-I 候选必须由原方程重解。公开文章早先算例按原合同，当前盲比较用一致的几何、真实掩码与数据。
- Fresnel 保留 TwoSpheres 专用标尺，配对文件内角标签，原始和官方复波分别定标。分包在线不包含 5.25 GHz 或 7.50–8.00 GHz 和任何 TP 答案。只根据合法 PP 真复波的可用检查点选材料，先落盘请求键完整的复预测，再执行离线评分。独立测量噪声标准未获得。
- 材料域是所有实物共享的中心 160 mm 立方盒。它避免比对资料所用的 125 mm 盒切掉标称 TwoCubes 的一部分。实物三维 IoU 以固定标称占据为参考，并标明尺度、离散上限和史料中摆位差异。没有把名义参考用作初始化或停止条件。

[原项目方案](https://raw.githubusercontent.com/migodam/b1-probabilistic-maxwell-imaging/abf0c1087e324445134f956751007f97d9058eb4/research/port_maxwell_gpu_fresnel_20261207/README.md) · [卷积 VIE 预条件已有工作](https://arxiv.org/abs/1903.07884) · [Parks 等的 GCRO-DR](https://doi.org/10.1137/040607277) · [3D FFT-CIE-I](https://doi.org/10.3390/jimaging5020027) · [Fresnel 原测量合同](https://doi.org/10.1088/0266-5611/25/2/024001)

