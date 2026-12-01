# 复波数虚拟吸收的算子与可检验主张

**同一原版 FFT-TSOM 更新只更换内部传播波数。** 若末阶段恢复无损后仍能得到不同的材料图，配对差来自这段有损路径。比较同一电流空间中的有损和无损轨迹能识别这项算法干预。把可见电流也解锁会改变可优化的自由度，另由四格实验识别。

## 改的是内部传播

固定实际波数 $k_0$、训练掩码 $M$、接收算子 $S$、入射场 $B$ 和观测 $Y$。取出射约定 $e^{-i\omega t}$。圆盘单元半径 $a$，$q=k_0+i\alpha$，中心距为 $d_{ij}$。生产反演直接计算含自项的离散算子。

$$
(G_q)_{ij}=\frac{i\pi q a}{2}J_1(qa)H_0^{(1)}(qd_{ij})\quad(i\ne j),\qquad
(G_q)_{ii}=\frac{i\pi q a}{2}H_1^{(1)}(qa)-1.
$$

在 $|q|d\gg1$ 时，Hankel 函数包含 $e^{ik_0d-\alpha d}$，长程重复照明会被压低。近程振幅、相位和自项也随 $q$ 连续改变。材料 $\chi$ 始终是实际频率下的实对比度，$\beta$ 与外部端口不随 $\alpha$ 改写。Zhong、Chen 等人的 NIE 和 CIE 用修改对比度处理多重散射，仍保留原物理方程。本轮临时变形的是内部 Green 核。Laplace–Fourier 波形反演已有用复频压低晚到能量的先例，其数据变换与目标函数和本轮不同。 [NIE 2016 作者全文](https://www.researchgate.net/publication/296475773_A_New_Integral_Equation_Method_to_Solve_Highly_Nonlinear_Inverse_Scattering_Problems) · [CIE 2019](https://www.mdpi.com/2313-433X/5/2/27) · [Shin 和 Cha 2009](https://doi.org/10.1111/j.1365-246X.2009.04102.x)

对固定材料令 $X=\operatorname{diag}(\chi)$，有损和无损状态的差满足

$$
J_\alpha-J_0=(I-XG_q)^{-1}X(G_q-G_0)J_0.
$$

在近谐振或非正规材料上，左边仍可能大。长程核衰减本身无法保证任意材料的 resolvent 范数、训练失配或全图误差单调下降。最后阶段的 $G_q=G_0$，两对因果臂此时执行相同更新，从各自历史状态继续。

## 一个连续的剂量

令 $L$ 为公开正方形反演窗边长，$x=k_0L/(2\pi)$。对每个发射源 $s$，$S_s,y_s$ 是实际训练掩码中的行和复观测。内部再照明量 $\rho$ 用一个有岭的可见电流估计构造。它只用原频传播与已采训练复场。

$$
j_{\rm lin,s}=S_s^H\big(S_sS_s^H+0.0025\|S_s\|_F^2 I\big)^{-1}y_s,\qquad
\rho^2 = \operatorname{mean}_s\frac{\|G_0j_{\rm lin,s}\|_2^2}{\|B_s\|_2^2}.
$$

$$
\alpha_0 L =
\frac{(x/1.75)^8}{1+(x/1.75)^8}
\frac{1}{1+(x/4.75)^{10}}
\frac{1}{\sqrt{1+\rho^2}},
\qquad
\alpha=(\alpha_0,\alpha_0/4,0).
$$

$x=1$ 的无载上界约为 0.0112，$x=1.0674$ 的上界约为 0.0187。公式随 $x^8$ 关闭低尺寸剂量，在 2–4 个波长处开启，再平滑压低更高的电尺寸。响应乘积 $(\alpha_0 L)\rho$ 小于等于无载电尺寸窗。这个乘积是公开加载代理的封顶。测试集中实际 $\chi$ 的谱半径、有效剂量以及真实优化效果各由数据检验。历史 R13/R14 已知的 $x=.96$ 与 Fresnel 2001 的 $x=1.0674$ 自然拿到小剂量。2005 的 6 GHz 窗宽约为 $4\lambda_0$，行程仍有有限剂量。 [剂量实现](dose.py) · [独立开发冻结](FROZEN_CONTRACT.json)

## 四格电流空间

对每种真实逐源掩码，原截断接收奇异分解给出当前确定性电流 $J_{d,s}$ 及 $V_s$。令 $P_s=V_sV_s^H$，$F_m^*$ 为原坐标的低频 IDFT。两个空间分别为

$$
J_s^{\rm Hard}=J_{d,s}+(I-P_s)F_m^*\gamma_s,\qquad
J_s^{\rm Soft}=J_s^{\rm Hard}+V_s\eta_s.
$$

Soft 的可达线性空间是 $\operatorname{ran}F_m^*+\operatorname{ran}V_s$，因为可把 $F_m^*$ 拆成 $P_sF_m^*$ 与 $(I-P_s)F_m^*$ 两项。两空间共用暗坐标的欧氏度量、逐源 PR+ 和线步，初始化 $\eta_s=0$。锁住 $\eta_s$ 的空间作用与伴随逐位等于 Hard。历史 Soft 使用全局 PR 和另外的投影坐标，本轮将它留作引擎迁移核验。 [引擎合同](engine/CONTRACT_ZH.md) · [独立设计审查](ASTRA_DESIGN_ZH.md)

四臂的 $\beta_J$ 固定为首级值，$\beta_\chi$ 逐阶段递减。共同 NIE 的两个 $\beta$ 同步经过相同节点，另有一条用文献 $\beta$ 节点或明确的参考节点。两条 NIE 仍使用本轮共同弱先验与实盒。SOM 和 CSI 按各自原电流空间运行，每臂做相同的原频评估。 [经典基线](baselines/README_ZH.md)

## 付费原频目标

每个审计先解原 Maxwell 方程，再用所有训练源和接收掩码评价同一目标。

$$
(I-XG_0)J_{\rm phys}=XB,\qquad
\Phi(\chi)=\frac{\|M(SJ_{\rm phys}-Y)\|_F^2}{2\|MY\|_F^2}+R(\chi).
$$

$R$ 是每个水平和竖直相邻差 $d=(\chi_i-\chi_j)/19.5$ 的均值。每边贡献 $10^{-4}d^2+10^{-4}(\sqrt{d^2+0.01^2}-0.01)$。在线选最早达到严格最低 $\Phi$ 且及时完成的合格候选。全部八臂保留步 0、每 50 步、最后 900 步，600 步后的更新严格用原核。原频物理残差以每源 $\|XB_s\|_2$ 归一。校验门为单精度 $5\times10^{-6}$，双精度 $10^{-8}$，零右端要求零残差。材料误差与真实留出复场只在全队列输出封存后计算。 [独立复核口径](audit/README_ZH.md)
