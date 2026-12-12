# 从正实插值到三场 Fisher 矩阵

[实验裁决](REPORT_ZH.md) · [数值复核](fisher.py) · [条件数表](evidence/fisher.csv) · [实际阵列谱](evidence/fisher_spectra.npz)

**两个可分开的命题。** 有理模型能表示非常窄的共振，但有限采样无法唯一决定所有无源延拓。已知弛豫时间时，两种频率在单体素上可以给出三维实切空间，但 16 口及四频给整幅图的可用信息有更低的上限。这两点限制了对实验成功的解释。

## 1　时间符号与正实性

A 沿用 PCB 电路的 $e^{+i\omega t}$，以 $s=i f_{\rm GHz}$ 表示按 $2\pi\,10^9$ 缩放的 Laplace 变量。B 采用 $e^{-i\omega t}$，物理 Laplace 变量为 $p=-i\omega$，因果延拓到 $\Re p>0$。若把电路与 B 级联须对同一正频的电路矩阵取共轭。两试验分别检验校准和成像，B 直接使用标称负载，A 的 2/4 口估计未进入 B 的 16 口系统。

裸 q 面导纳 $U(s)$ 互易时复对称。实系数、右半平面解析、$U(s)+U(s)^H\succeq0$ 定义无源正实类。电容和零频电感项先剥离，剩下严格稳定的适当有理部分可用虚轴实部和高频极限检查。实部与虚部受因果解析性共同约束，使用色散积分时要处理常数、导电极点和多项式项。有限带 Hilbert 变换没有给出这类模型的唯一外推。

B 的 Debye 模型在物理 Laplace 变量中为
$$
\epsilon_r(p)=\epsilon_\infty+\frac{\Delta\epsilon}{1+p\tau}+\frac{\sigma_s}{p\epsilon_0}.
$$
$(\epsilon_\infty,\Delta\epsilon,\sigma_s)\ge(1,0,0)$、$\tau>0$ 时，总位移加传导导纳密度 $p\epsilon_0\epsilon_r(p)$ 正实。因为 $\Re[p/(1+p\tau)]=(\Re p+\tau |p|^2)/|1+p\tau|^2$。这个断言针对总响应，浸没液差值可有负实部。$p=-i\omega$ 给出正虚部损耗。Cole–Cole 的非整数幂分支与多弛豫时间没有在本次三参数模型中估计。

## 2　高 Q、估计方差与两个反例

令 $r>0$，$L,C>0$，$v$ 为实向量。串联支路
$$
Y(s)=\frac{sC}{LCs^2+rCs+1}\,vv^T,\quad
s_\pm=-\frac{r}{2L}\pm i\sqrt{\frac1{LC}-\frac{r^2}{4L^2}},
\qquad Q=\frac{\sqrt{L/C}}{r}
$$
是实部为正的阻抗 $r+sL+1/(sC)$ 的倒数乘半正定矩阵。令 $r$ 趋零，正实性仍允许任意大的有限 Q。固定网格的二阶差惩罚在峰两侧压制同样的快速变化。有理基只需一对极点就能表示该支路。极点的阻尼不必大于频率步长。

降噪需另一步论证。在固定极点、正确白化、局部线性且模型包含真值的条件下，设白化局部观测 $y=Bc+e$，噪声为单位协方差，$P=B B^+$。投影估计 $Py$ 的白化总方差由实观测维数降到 $\operatorname{rank}B$。模型失配时风险增加 $\|(I-P)y_0\|^2$。高杠杆频点可能几乎不降方差。求极点、选阶、无源修正及非线性根跳变后不再有这个精确风险公式。实验用同件独立噪声重放和全频最坏值检查这两面。

**低阶模型也会漏采窄峰。** 取单位峰值 $[1+Q(s/f_*+f_*/s)]^{-1}$，令 $f_*=2.5375$ GHz 在相邻格正中。25 MHz 栅格上，Q 为 53.4、500、5000、50000 时，最近格最大幅值依次只有 0.8855、0.1994、0.02035、0.002035。任意有限噪声下均能构造不可可靠检测的单位峰。

**全部格点完全相同的无源延拓。** 对任意有限非零样点 $f_j$，定义
$$
H(s)=\left(1+\sum_j a_j\,\frac{s}{s^2+f_j^2}\right)^{-1},\qquad a_j>0.
$$
每一项是 $1/(s-if_j)$ 和 $1/(s+if_j)$ 的正组合，故括号内在右半面实部至少 1。其倒数稳定正实，虚轴极点在取倒数后成为零点，其余轴上括号实部为 1。于是 $U$ 和 $U+Hvv^T$ 在所有测量点、三条支路及其外载上严格相同，却可在格间相差很大。以本扫频 $a_j=10^{-3}$，140 个中点的 $|H|$ 最小 0.9940。该例阶数高，反驳无条件唯一性。不推翻低阶且充分采样时的辨识。

## 3　三臂与正实 VF–GLS

母论文 §3.2 的 $F_j=A_j-B_j(D_j+U)^{-1}B_j^T$，令 $T_j=B_j(D_j+U)^{-1}$。A/B 差对 $H$ 的微分为 $T_BHT_B^T-T_AHT_A^T$。再加 C/A 差后，局部满列秩要求两个算子的零空间交为零，并要求接收图表局部可逆。全局仍可多根。一个错误轨迹能被排除的充分条件是其所有允许的原波预测与正确轨迹在白化范数下相距 $>2\eta$，且噪声范数 $\le\eta$、正确轨迹可达。三角不等式即证。若仅要求正实，上节反例说明没有普适的正间隔。实验保留父解的第三臂见证选支，随后用 VF 约束整段曲线。因局部法已在可枚举多根格选对，无法证明 VF 又独立消除了伪根。

`a_vf.py` 采用 [Gustavsen 与 Semlyen 的 VF 移极](https://www.sintef.no/globalassets/project/vectfit/vector_fitting_1999.pdf)，拟合
$$
U(s)=D+sE+K/s+\sum_\ell R_\ell/(s-p_\ell).
$$
共轭对一并计入阶数，矩阵互易，非实极点与留数共轭成对。移极时所有上三角响应共用一个分母，反射不稳定极点。把实增广局部解记作 $u_f$，$\Sigma_f$ 为原五锚传播及联合接收协方差，$J_f$ 为三臂原波对 $u_f$ 的实切线。对 $\Sigma_f^{-1/2}J_f$ 做薄 QR 得 $R_f$。固定极点用线性最小二乘消去留数，再以投影切线迭代极点，目标为 $\sum_f\|R_f(u_f-U_f)\|^2$。这是原波 GLS 的局部二次近似。最终模型另回到非线性原波检查，以修正后白化 SSE 加 $2kN/(N-k-1)$ 排序，$k$ 是实系数及极点参数数目。受限模型的有效自由度、噪声传播和数据驱动移极带来近似，AICc 仅作选模规则。

**全轴检查。** 去掉 $sE+K/s$，将其余部分写成 $D+C(sI-A)^{-1}B$。记 $D_\delta=2(D-\delta I)$，$\delta=10^{-6}$。检查 $E,K\succeq0$、严格稳定、$D_\delta\succ0$，再求
$$
\mathcal H=
\begin{bmatrix}A&0\\0&-A^T\end{bmatrix}
-\begin{bmatrix}B\\C^T\end{bmatrix}D_\delta^{-1}
\begin{bmatrix}C&-B^T\end{bmatrix}.
$$
由矩阵行列式引理，除稳定极点及其镜像外，其虚轴特征值正对应适当部分的 Hermitian 实部有特征值等于 $\delta$。从无穷远正定出发，无虚轴根即全轴保持正裕量。违反处以最小特征向量加入线性割，在加权系数坐标中最小改动，必要时对角平移再检查。稳定极点本身不保证无源。这里使用双精度容差，不能称区间算术认证。检查思想见 [Hamiltonian 穿越与奇异性](https://www.sintef.no/globalassets/project/power-systems/publications/a_half_size_singularity_test_matrix_for_fast_and_reliable_passivity_assessment_of-rational_modelsjp1.pdf) 和 [SINTEF 无源强制说明](https://www.sintef.no/en/software/vector-fitting/passivity/)。[格间负实部单元试验](evidence/a_checks.json) 的全部采样点实部大于 0.9998，却在 2.2125 GHz 降到 −1。两次穿越均被检出。


## 4　开路场、端口切线和因果延续

三维系统采用母论文第 11 页式 (11)–(15)。在固定频率记
$$
X=\operatorname{diag}(\chi_v I_3),\quad E=(I-GX)^{-1}B,\quad
Z=Z_b+\kappa B^T X E,\qquad G=G^T.
$$
母论文在正交平衡及物理电流下取 $\kappa=+i\omega\epsilon_0$。高分辨率数值基准的 $B$ 是归一化点偶极场，直接使用 `physics.py` 的 $\kappa_{\rm num}=-i\,{\tt coupling}\,h^3$ 和 $\chi_v=\epsilon_{r,v}/\epsilon_b-1$。两个约定分别随各自的源、配对和场归一化使用，避免把物理系数再乘进已离散的核。用 $E$ 表示开路矩阵的 16 个右端，取 $E_v\in\mathbb C^{3\times16}$。

由 $\delta E=(I-GX)^{-1}G\delta X E$ 及 $I+X(I-GX)^{-1}G=(I-XG)^{-1}$ 得
$$
\delta Z=\kappa E^T\delta X E,\quad \delta U=-U\delta ZU,\qquad
\delta S=2P\,\delta Z\,P,\quad P=(I+Z)^{-1},\quad S=I-2P .
$$
这里 $U=Z^{-1}$，$S$ 采用单位归一化参考阻抗。所有互易配对取普通转置，只有实内积、似然和 Fisher 中取共轭。

设母文上游变换 $W_t=(A\Delta U+B_N)(C_N\Delta U+E_N)^{-1}$，背景固定，令 $V=EU$。固定 $\tau$ 下第 $v$ 个体素的三个实参数 $\theta_{v,a}\in\{\epsilon_\infty,\Delta\epsilon,\sigma_s\}$ 有下列复波导数
$$
c(\omega)=\left(1,\frac{1}{1-i\omega\tau},\frac{i}{\omega\epsilon_0}\right),\qquad
\boxed{\frac{\partial W_t}{\partial\theta_{v,a}}
=-\frac{\kappa c_a}{\epsilon_b}(A-W_t C_N)V_v^TV_v(C_N\Delta U+E_N)^{-1}} .
$$
若使用 $X=\epsilon_r-1$ 则相应置 $\epsilon_b=1$。带下游支路时先对每条 $F_j$ 作双边乘法，再经过接收图表。背景差分沿相同链处理。

实验 B 观测为开关态 $k$ 的主动口复波。按主动 A、被动 B 重排，令
$$
L_k=\begin{bmatrix} I \\ (I-\Gamma_k S_{BB})^{-1}\Gamma_k S_{BA}\end{bmatrix},
\qquad W_k=S_{A,:}L_k,\qquad T_k=E P L_k .
$$
对负载约束求微分并用互易性，可得 $\delta W_k=L_k^T\delta S L_k$，故
$$
\boxed{\frac{\partial W_k}{\partial\theta_{v,a}}
=\frac{2\kappa}{\epsilon_b}c_a(\omega)\, T_{k,v}^T T_{k,v}} .
$$
额外开路探头电压的一半为 $H=Z_{h,:}PL_k$，其导数由 $\delta P=-P\delta ZP$ 和 $\delta L_{k,B}=(I-\Gamma_k S_{BB})^{-1}\Gamma_k(\delta S)_{B,:}L_k$ 给出。它只作核验和预测。公式要求体方程、端口和开关回路逆存在且背景与硬件对材料参数固定。每个新频率或新材料要重建场，24 码及三个参数方向只复用这一组场，新增的伴随体解数为零。[五频差分](evidence/b_check.json) 已逐方向检验真实装载、探头、上三角压缩和匹配驱动。

**延续的范围。** $p=\eta-i\omega$、$\eta>0$ 时因果介质函数在右半面无极点，传播核随传播距离衰减。若仪器和端口负载也有可计算的因果延拓，可令 $\eta$ 逐步下降。虚拟复频数据必须另有可识别的来源及协方差。只凭本次四个实频点不存在唯一的虚拟测量。这里执行的是实频延续，先 2.4、3.0 GHz，后加入 3.6、4.2 GHz。4.6 GHz 仅作预测和评分，未构造虚拟复频数据。

## 5　单体素三参数的精确秩与 Fisher 界

先固定其他体素。令 $h_f=\partial\operatorname{ut} W/\partial\epsilon_{r,v}$，按各频各正交分量等方差的热噪声白化，堆叠 24 码。设 $w_f=\|h_f\|^2$、$p_f=w_f/\sum w_f$，零灵敏度频率可删去。取 $\omega_0=2\pi\cdot3$ GHz，$\sigma_0=\omega_0\epsilon_0=0.1668975$ S/m，以 $(\epsilon_\infty,\Delta\epsilon,\sigma_s/\sigma_0)$ 为坐标。仅优化器使用 3.3 GHz 及额外的 16 倍材料尺度，二者经对角重标度相连。条件数随单位改变。

写 $x_f=\omega_f\tau,\ d_f=(1+x_f^2)^{-1},\ t_f=\omega_0/\omega_f,\ x_0=\omega_0\tau$。每个非暗频点的实、虚两列方向等价于如下两行
$$
A_f=\begin{bmatrix}1&d_f&0\\0&x_fd_f&t_f\end{bmatrix}.
$$
这是因为同一复向量 $h_f$ 和 $ih_f$ 实正交且等长。将 $F$ 除以总权重，得到
$$
G=\sum_f p_f A_f^T A_f=
\begin{pmatrix}1&\mu&0\\\mu&\mu&x_0\mu\\0&x_0\mu&\nu\end{pmatrix},\quad
\mu=\sum p_fd_f,\quad\nu=\sum p_f t_f^2 .
$$
剔除常实部和欧姆电导，令 $\beta=x_0\mu/\nu$。剩余信息精确为
$$
D=\mu-\mu^2-(x_0\mu)^2/\nu
=\sum_f p_f\left[(d_f-\mu)^2+(x_fd_f-\beta t_f)^2\right],\qquad \det G=\nu D.
$$
这也给出数值稳定的求值式。**当 $\tau>0$ 已知且存在两个不同的正频率、各有非零复灵敏度时，$d_f$ 严格单调，故 $D>0$，秩为 3。** 单频只有秩 2，零灵敏度时秩 0。$\tau=0$ 时两种介电参数只能通过和出现。若相位丢失、窗口存在任意独立复增益或其他干扰参数的变化可吸收材料变化，需重算投影后的秩。一般正定噪声白化保秩，但未必保留下述等方差常数。

取 $v=(-\mu,1,-\beta)^T$。因 $v^TGv=D$，最大特征值至少为 $\max(1,\nu)$，又由 $\lambda_1\lambda_2\le(\operatorname{tr}G)^2/4$ 得到显式双边界
$$
\boxed{\frac{\max(1,\nu)(1+\mu^2+\beta^2)}{D}\le\kappa_2(F)
\le \frac{(1+\mu+\nu)^3}{4\nu D}} .
$$
$F^{-1}_{22}=1/(D\sum w_f)$ 给出无偏局部估计的弛豫强度方差下界。若频率集中在正的固定中心，两侧权重不消失，则 $D$ 按相对带宽的平方衰减。固定 $\tau$ 下小 $\Delta\epsilon$ 本身不使这三列自动降秩，却使相对误差下界按 $1/|\Delta\epsilon|$ 放大。若再估计 $\tau$，新列为 $\Delta\epsilon\,i\omega/(1-i\omega\tau)^2$，确会在弱色散极限消失。

|频率 GHz，等权|秩|下界|实际 Fisher 条件数|上界|
|---|---:|---:|---:|---:|
|3.0|2|∞|∞|∞|
|2.4、4.2|3|123|229|391|
|2.4、3.0、3.6、4.2|3|200|386|655|
|2.99、3.01|3|8.67×10⁵|1.69×10⁶|2.85×10⁶|
|2.999、3.001|3|8.67×10⁷|1.69×10⁸|2.85×10⁸|
|相同四频，τ 缩短到 0.1 ps|3|2.84×10⁶|5.68×10⁶|9.60×10⁶|

两端频点的条件数较小。未归一化 Fisher 矩阵在增加独立观测后按半正定次序不减。具体的两个被动三元组 $(3.116,1.592,0.050)$ 和 $(2.17264531,2.592,0.01141937)$ 沿单频零向量相差整整一个 $\Delta\epsilon$ 单位，在 3 GHz 同波，2.99 与 3.01 GHz 的介电常数绝对差仅约 0.0015，到 4.6 GHz 则达 0.191。数值见[反例](evidence/fisher.json)。

## 6　从一个体素到一幅图

若同时放开其他变量或标定参数，局部独有信息是 $J_v^T(I-J_{-v}J_{-v}^{+})J_v$，其中 $J$ 已实化和白化，未加正则。故三列自身满秩只是必要检查。严格内点的全场无约束一阶可辨识要求堆叠矩阵满列秩。盒边界的可行方向另论。

每频实观测总数为 $2\times24\times10=480$，但都通过对称 16 口复 $S$，材料实秩至多 $16\times17=272$。四频对 1000 个活动体素、3000 个实未知的秩至多 1088，至少 1912 个自由方向一阶不可见。空浸没液的 24 码复网络导数每频列秩均为 136。左 QR 压缩后做真实全阵 SVD，$10^{-9}$ 相对门下数值秩 1080，只有 83 个单位范数方向的奇异值大于一个实噪声单位。冻结其他体素时的单体素条件数范围为 358 至 468，中位 417。若人为限为每场 27 个低频三维余弦模态，实秩为 81/81，但最小奇异值只有 0.0540。该子空间只用于诊断。完整逆解未获得该低秩先验。

![单体素带宽依赖和 16 口真实切线奇异谱](figures/fisher.png)

[早期多频三维 Debye 逆散射](https://pmc.ncbi.nlm.nih.gov/articles/PMC2921423/) 已讨论已知时间常数的三场耦合，[多频 TSVD 工作](https://pmc.ncbi.nlm.nih.gov/articles/PMC4175716/) 已考察三场的可恢复性。本轮贡献限于将三端口平面切线、正实校准反例、显式 Schur 余量和装载秩界落实到这组配对波数据上，不主张首创 Debye 成像或 VF。
