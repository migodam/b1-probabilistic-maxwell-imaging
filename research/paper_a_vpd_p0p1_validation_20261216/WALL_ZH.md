# 六个有限电导腔壁的场解与数值边界

本节只讨论壁面损耗的正演与独立核验。反演仍使用 [冻结页](FREEZE_ZH.md) 中的名义 PEC 加均匀体损耗。所有正演均在空气体域令 $\epsilon_b=1$，只有目标内部保留规定损耗。六面使用同一 Leontovich 表面阻抗。理想铜与额外表面耗散分别取 $\sigma=5.8\times10^7$ 和 $9941.3720\ \mathrm{S/m}$。第二个数由名义腔的空场首模能量公式确定，仅代表达到相近线宽的等效损耗表面。它不能解释成实际铜板，也不能代表接缝、粗糙度、端口辐射与外部损耗的实测值。

## 1　表面条件与无源性

母程序取 $e^{-i\omega t}$。令 $n$ 从腔内指向金属，真空波阻抗为 $\eta_0$，$h=\eta_0 H$。长度单位固定为 0.1 m，$k=0.1\omega/c$。与题意中正时间号互为共轭，负时间号下采用

$$
Z_s=(1-i)\sqrt{\pi f \mu_0/\sigma},\quad z=Z_s/\eta_0,\quad
E_t= z h_t\times n,\quad
d=n\times E=\frac{z}{ik}(\nabla\times E)_t .
$$

此处 $f$ 为 Hz，程序接口输入 GHz。[SLAC-PUB-11860，第 3 页](https://www.slac.stanford.edu/pubs/slacpubs/11750/slac-pub-11860.pdf#page=3) 采用同一时间号、法向与 Leontovich 关系。上式阻抗的量纲用 SI。它描述局部、均匀、厚于趋肤深度的良导体极限。下文只求解这条表面条件，不解析金属内部和尖角的微观边界层。

记 $A=\nabla\times\nabla\times-k^2$，$P$ 表示对各归一化电流基的展开。PEC 开路响应为 $G_0=k^2P^T A_{\rm PEC}^{-1}P$，用原 Ewald 核计算，包括纵向及分布自项。取所有面的正交实切向基 $q_j$，把 $d$ 与切向旋度投到相同基上。设 $V_j$ 为 $A V_j=0$ 且 $n\times V_j=q_j$ 的场，定义

$$
K_{rj}=\int_{\partial\Omega}q_r\cdot\nabla\times V_j\,dS,\qquad
C_{ji}=-\int_\Omega V_j\cdot P_i\,dV .
$$

对 $W_i=A_{\rm PEC}^{-1} P_i$，将 $V_j\cdot A W_i-W_i\cdot A V_j$ 体积分，PEC 的 $n\times W_i=0$ 使对应表项消失，余项为 $-\int q_j\cdot\nabla\times W_i$。故 $C$ 就是 PEC 解的旋度迹。体源系数 $s$ 产生 $k^2 W s+Vd$，相应迹为 $k^2Cs+Kd$，代回上式得到

$$
(I+izK/k)d=-izkCs,\qquad
G_z=G_0+izk C^T (I+izK/k)^{-1} C .
$$

在实频避开 PEC 极点时 $K$ 实对称。对任一实特征值 $\kappa$，有

$$
\Im\frac{i k z}{1+i z\kappa/k}=\frac{k\Re z}{|1+i z\kappa/k|^2}\ge0 .
$$

所以 $G_z^T=G_z$，且 $(G_z-G_z^*)/(2i)$ 半正定，此处星号表示共轭转置。这个判断只保证表面 Galerkin 系统的互易和无源，不保证截断误差很小。对体素和端口间的所有块施加同一修正，在此基础上才消去材料极化电流和匹配端口。

## 2　无需截断法向模态的实现场

在坐标轴 $a$ 的面上写 $n=s\hat a$，$s=\pm1$。选 $l,b$ 为另两轴，记 $p_j=m_j\pi/L_j$，$S_j,C_j$ 为归一化正弦、余弦函数。$C_j$ 在零次取 $L_j^{-1/2}$，非零次归一化因子均为 $(2/L_j)^{1/2}$。面基 $q=\hat l S_l C_b$ 取 $m_l=1,\dots,N$ 和 $m_b=0,\dots,N$，遍历两种极化与六面，共 $12N(N+1)$ 项。

令 $\gamma^2=k^2-p_l^2-p_b^2$，$u=\sin(\gamma r)/\sin(\gamma L_a)$，正面激励时 $r=x_a$，负面时 $r=L_a-x_a$。取 $D=s\epsilon_{lab}$，对应真空延拓为

$$
V_b=D S_l C_b u,\qquad V_a=-D\frac{p_b}{\gamma^2}S_l S_b u',\qquad V_l=0 .
$$

撇号表示对 $x_a$ 的导数。由 $u''=-\gamma^2 u$ 可见 $\nabla\cdot V=0$，各分量又满足 Helmholtz 方程，因此满足 Maxwell 旋度方程。输入面的 $n\times V=q$，其余五面的切向电场为零。三个旋度分量为

$$
(\nabla\times V)_l=s(1+p_b^2/\gamma^2)u'S_l C_b,\qquad
(\nabla\times V)_b=-s\frac{p_l p_b}{\gamma^2}u'C_l S_b,\qquad
(\nabla\times V)_a=-s p_l u C_l C_b .
$$

沿相同法向的测试项，两个切向整数必须分别相等。测试极化 $r'$ 与源极化 $l$ 的块为 $(k^2\delta_{r'l}-p_{r'}p_l)/(\gamma\sin(\gamma L_a))$，同面再乘 $\cos(\gamma L_a)$。对另一法向 $d$ 的面测试，共同切向整数必须相等。沿 $a$ 的投影用分部积分得到

$$
\int S_a u=-\frac{s p_a C_a(x_{a,s})}{p_a^2-\gamma^2},\qquad
\int C_a u'=-\frac{s \gamma^2 C_a(x_{a,s})}{p_a^2-\gamma^2}.
$$

其中 $x_{a,s}$ 为源面坐标。将上述两式代入旋度分量，交叉面元素等于
$(p_{r'}p_l-k^2\delta_{r'l}) C_a(x_{a,s}) C_d(x_{d,t})/(|p|^2-k^2)$。
合并两个面标签即得三个整数。$C$ 直接对矩形脉冲积分，任一轴上的正弦或余弦因子在中心取值再乘宽度平方根及 $\sin(pw/2)/(pw/2)$，法向取 $p=\gamma$。这样六面互耦及倏逝场均参与线性求解。程序限定避开裸腔极点的给定实频，未对极点处分开相消的大量做数值补救。

## 3　空腔品质因数如何定义

此处的 $Q$ 为**没有实体加载端口与目标时的壁损耗品质因数**。以首模 $E=\hat z S_x S_y/\sqrt{L_z}$ 为例，$k_0^2=p_x^2+p_y^2$。归一化旋度在六个面上的平方积分为

$$
U=4p_x^2/L_x+4p_y^2/L_y+2k_0^2/L_z,\qquad
Q^{(1)}=\frac{\eta_0 k_0^3}{(\Re Z_s) U}.
$$

前两项分别包含两面，每一面的非零阶余弦边值平方为 $2/L$。第三项含两端面的全部横向旋度分量。将平均电磁储能乘角频率，除以 $\frac12\Re Z_s\int |H_t|^2$，并用 $\nabla\times E=ik_0 h$，即得一阶 $Q^{(1)}$。等效表面用 $Q^{(1)}=300$ 解出 $\sigma$，两种表面均按 $\sqrt f$ 更新。

独立复极点检验将 $K=u u^T/(k^2-k_0^2)+K_0$，其中 $u$ 是上述首模的切向旋度迹，$u^T u=U$。对表面矩阵用秩一行列式恒等式，非平凡解条件为

$$
k^2-k_0^2+\frac{i z(k)}{k}u^T(I+iz(k) K_0/k)^{-1}u=0.
$$

从一阶解迭代复频并检验原齐次方程，报告 $Q=-\Re k/(2\Im k)$。这个量与装上介质及匹配线路后的总线宽有区别。

## 4　数学核对与网格敏感性

- [恒等式核对](tables/wall_identity.csv) 取面阶 $N=3$，在 $0.997,1.022,1.318$ 倍首模处直接将解析场投回六面。每面 $32\times32$ Gauss 积分得到边界输入单位阵相对误差不超过 $5.06\times10^{-15}$，旋度迹矩阵与解析交叉面公式的差异不超过 $8.37\times10^{-15}$。另对 18 个口按 PEC 体模逐个累加法向整数，直接计算 $C$。用 512 与 4096 作末项，三频相对差异最大值从 $5.66\times10^{-6}$ 降至 $8.64\times10^{-8}$。正式计算用解析延拓。
- [复极点](tables/wall_resonance.csv) 取 $N=6$。铜在首模处 $\Re Z_s=11.805$ mΩ，趋肤深度 1.461 μm。其裸腔极点为 $2.047195755-0.0000446702 i$ GHz，$Q=22914.54$。等效表面为 901.657 mΩ 和 111.56 μm，极点 $2.043828342-0.003406963 i$ GHz，$Q=299.95$。额外表面损耗将首模实部下移约 3.412 MHz，单靠匹配 $Q$ 无法消除此频偏。
- [空腔阶数效应](tables/wall_empty.csv) 按 $N=3,6,8$ 逐级求解 11 频、18 口。$N=6$ 有 504 个边界系数，增加到 864 后，铜与等效表面的空腔匹配响应 $T_0$ 最大相对差异分别为 $1.43\times10^{-10}$ 和 $1.77\times10^{-7}$。表中相邻阶差归一到后一个阶数。所有 $N=6$ 空腔原核虚部最小特征值大于 $5.2\times10^{-9}$，16 口 $S$ 的最大奇异值低于 0.991。
- [加载阶数效应](tables/wall_loaded.csv) 仅用母研究中已经公开的开发形状 −1，按 $6^3$ 体网、每元 $5^3$ 采样，检验上述三频的匹配及开路读数。$N=6$ 对 8 的扣空场最大相对差异为铜 $3.46\times10^{-11}$ 和等效表面 $1.71\times10^{-7}$。这项试验不增加测试样本数，也不约束全部正式体模、频率、端口与网格的最坏误差。

## 5　复算与成本

在本目录运行以下命令。第一步以存档开发件和空腔验证公式及阶数，第二步从冻结种子生成两种壁损耗的正式正演。已有成对输出时跳过该材料。若需全量重算，可在新目录仅复制本目录源文件及 source 子目录后执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python walls.py verify loaded
python walls.py generate
```

[六件逐频正演](tables/wall_forward.csv) 的每件两种金属共享无体损耗的 PEC 核。按每件首条铜记录的 `pair_wall_s` 求和，得到精确双工况程序用时，起点在读取材料生成器之后，终点在全部两种壁损、体内求解、匹配、误差检查与进度输出之后，另行归档的压缩、文件写入与传输排除。相同件号、频率的 `shared_pec_s` 只计一次。每个 npz 文件的 `wall` 各分摊一半准备与建核时间，其余为本表面下的单独步骤，不作为双工况总计。空腔与恒等式验证用时 3.716942 s，开发件阶数验证 2.458858 s。两者单列。
