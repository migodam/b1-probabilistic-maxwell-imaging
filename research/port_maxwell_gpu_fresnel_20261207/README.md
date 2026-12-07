# Port–Maxwell 三维求解提速与 Fresnel 盲预测

2026-12-07

**2026-12-08 更新**　[真实 Colab T4 账本、Fourier–Local 新推导与 Fresnel 3D 标尺](refine/README.md)。下文保留初始方案及 CPU 阴性对照。

**负虚移位有收缩理论，端到端 2–4 倍提速仍待测。** 当活跃区域只有一种介质，逐胞元预条件在该区域等于乘同一个复数。原始状态 GMRES 在精确算术下做同样的更新。能检验虚移位价值的是同时存在多种材料、空腔或连续对比度的迭代状态。Fresnel 的三件测试实物检验校准后的复波外推。它们的标称介电常数约为 2.3–3.05，强散射仿真的介电常数 5–8 由独立算例覆盖。

本轮已完成 81 维三维见证的 FP64 CPU 回放、IOP 原始文件及缺测掩码审计、实际数据分包和离线评分入口。XINAN 上的 RTX 4060 Laptop GPU 本轮连接超时。GPU 微基准有入口，四臂的大网格求解、TwoSpheres 幅相标定、三件实物盲预测和速度比均待执行。已核对前期 [X-Series 定理](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/observation_x_series_20261206/) 和 [Port–Maxwell 互易切线](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_inversion_bench_20261206/)。

## 1. 局部预条件与免特征值选型

### 原方程和收敛边界

把电流归一化为 $J=XE$，其中 $X=\varepsilon/\varepsilon_b-I$，$G$ 是已经包含自项的原物理 Green 算子，$F$ 是入射场。令 $M=I-XG$，$b=XF$，$B=B_0-itI$，$B_0=cI$。主臂取 $c=1/3$，另有 $c=1/2$ 的静电对照。$t$ 与 $B$ 一样是无量纲的。预条件就是给原方程左右乘容易求逆的局部矩阵，解的仍是同一个 $J$。

$$
A_t=I+XB,\quad C_t=X(G+B),\quad M=A_t-C_t,\quad
R_B=A_t^{-1}X=X(I+BX)^{-1}.
$$

左预条件解 $A_t^{-1}MJ=A_t^{-1}b$，此时 $A_t^{-1}M=I-K_B$ 和 $K_B=A_t^{-1}C_t$。右预条件解 $M A_t^{-1}z=b$，读回 $J=A_t^{-1}z$。两者相似。右 GMRES 直接最小化原方程残差，左 GMRES 另算原残差作验收。每个活跃张量胞元的 $3\times3$ 求逆只在材料或频点改变时做一次。各向同性情形只存一个复除数。对张量先判断小块条件并核验求逆，不在 Krylov 循环内重新分解。接触项 $-I/3$ 已在 $G$ 中，$B_0$ 只进入预条件。

对 $F,G$ 固定的材料更新，$M\,\delta J=\delta X(F+GJ)$。同一预条件可用于状态和这条切线方程。若加载本身改变 $F,G$，切线右端还要加 $X(\delta F+\delta G\,J)$。保持原方程的精确导数，$t$ 作为求解器参数无需进入材料 Jacobian。

只要 $A_t$ 可逆，$\|K_B\|_2<1$ 等价于 $D_B=A_tA_t^H-C_t C_t^H\succ0$。采用 $e^{-i\omega t_\mathrm{time}}$ 时，无源符号对应 $\operatorname{Im}_H X\succeq0$ 与能量坐标中的 $\operatorname{Im}_H G\succeq0$。已锁定恒等式给出 $D_B=D_0+2t\mathcal E$。它支持负虚移位。即使存在 $q=\|K_B\|_2<1$，它也只给左预条件 GMRES 的保守界 $q^k$，因为它可以选用多项式 $(1-z)^k$。

### 每个探针用一次 Green 伴随

选择若干列 $u$ 试探材料区、界面和入射场可能激发的方向。对一个探针定义

$$
v=X^Hu,\quad a_0=u+B_0^H v,\quad c_0=G^H v+B_0^H v,\quad
a=\|a_0\|^2,\quad d=a-\|c_0\|^2,\quad k_u=\|v\|^2,
$$

$$
\ell=-\Im(a_0^H v)=u^H\operatorname{Im}_H X\,u,\qquad
s=\ell-\Im(v^H G^H v)=u^H\mathcal E u.
$$

$a_t=a_0+itv$ 与 $c_t=c_0+itv$，所以这个方向上的**精确**收缩余量为

$$
g_u(t)=1-\frac{\|c_t\|^2}{\|a_t\|^2}
      =\frac{d+2st}{a+2\ell t+k_u t^2}.
$$

局部块以外只需一次 $G^H v$。令分子导数与分母导数相消，得到 $k_u s t^2+k_u d t=sa-\ell d$。无源时 $sa-\ell d=(s-\ell)a+\ell\|c_0\|^2\ge0$。当 $k_u,s>0$，有限的单探针最优值为

$$
t_u^\star =
\frac{\sqrt{d^2+4s(sa-\ell d)/k_u}-d}{2s}.
$$

根接近零时用有理化的同值公式减小舍入误差。$k_u=0$ 时这条探针不限制 $t$。$s=0$ 时虚移位不会把非正方向余量变正。$d>0$ 的此类方向取 $t=0$ 最好。离散若给出显著负的耗散，检查自项、坐标权重及加载算子后再解释，截去负值会改变证据。

实际用 4 条探针作首轮，每条只增加一个单列 Green 应用。先用开发算例冻结探针构造。异质体覆盖一个入射方向、一个沿材料梯度的界面方向和两种局域场。共享 $t$ 的选法是最大化 $\min_u g_u(t)$。对目标余量 $q>0$，逐探针求

$$
q k_u t^2+(2q\ell-2s)t+qa-d\le0.
$$

在 $[0,t_\mathrm{cap}]$ 上求这些区间的交，然后对 $q$ 二分。首轮上限用 $t_\mathrm{cap}=1/\max_j\|A_{0,j}^{-1}X_j\|$。标量用复数模，张量可用 Frobenius 范数（元素模平方和开根）保守替代，计算只涉及 $3\times3$ 局部块。无共同正余量就回到 $t=0$，记录失败。每个材料锚点、频率内保持 $t$ 固定。若要在同一次线性迭代内动态改变它，使用灵活 GMRES 并记下额外预条件向量。试探只覆盖选到的方向，不能证明全空间收缩或最快 Krylov。候选与 $t=0$ 做同两步右 GMRES 原残差比较可用于工程选择，试探次数和开销在各臂冻结，在线试探全部计费。逐胞元 $t_j$ 仍可作局部预条件，但 $\Delta D=i(M T X^H-XT M^H)$ 对 $T=\operatorname{diag}(t_j I)$ 未必半正定。共享 $t$ 的定理不能直接套过去。

取非常大的 $t$ 时，$K_B$ 在非零对比度的各向同性活跃区趋于单位算子，固定点迭代会变慢。右 GMRES 对全局复标量缩放不敏感，所以这个极限不能单独判 Krylov 变慢，具体看异质材料的相对缩放和原残差。若整个活跃支撑的 $X=xI$，状态从空初值出发且右端 $XF$ 在支撑内，$A_t$ 在活跃空间恰为一个复标量。此时 GMRES 每一步的物理解相同。有耗的均匀体也成立。若切线允许在空气中生长材料，右端 $\delta X E$ 可以出支撑，需要单独计费和测试。体素化产生混合填充的边界同样是异质情况。

**实际回放。** 复用 2026-12-06 的 81 个三维离散场自由度和 5 个入射列。$t$ 在所设上限附近取 0.532。该方向公式与显式矩阵测得的余量差 $1.28\times10^{-15}$。最差抽样余量从 $-0.992$ 到 $+0.378$。均匀态五列的 GMRES 步数在三臂都是 90、83、67、68、68。异质锚点不移位 261 步，纯实移位 253 步，加虚移位 255 步，五列均满足原残差 $10^{-5}$。这是反对“抽样收缩提升就会提速”的实测小例。样本级原残差在 [回放数据](cpu_replay.json)，[回放代码](shift_probe.py) 使用 [原冻结数组](https://raw.githubusercontent.com/migodam/b1-probabilistic-maxwell-imaging/main/research/observation_x_series_20261206/witness_arrays.npz)。

## 2. 四臂基准、RTX 4060 和端到端脚本

### 同一个状态方程上的微基准

| 臂 | 内解比较 | 外层比较 |
|---|---|---|
| 原 VIE | 无预条件 GMRES(24) 与稳定双共轭梯度 BiCGSTAB。后者整步通常两次 Green 应用 | 同一个 DBIM–LM |
| 局部预条件 | 真自项块 Jacobi $A_J=I-XG_{jj}$，实移位 $c=1/3,1/2$，再加同一个 $-it$。主用右，左作消融 | 原外层、初始化、阻尼、内层容差、材料盒及正则均匹配 |
| 矢量 CBS | Krüger 及 Vettenburg 的矢量收敛 Born 级数。先按原背景、吸收边界及截断规则复现，再做共同物理算子对照 | 作为同一 DBIM 的内解，原论文前向版本成本单列 |
| 3D FFT-CIE-I | 固定材料时可测 CIE 实移位固定点或它的 Krylov 加速。后者等同对应实移位臂 | Zhong–Xu 的 CIE-I/FFT-TSOM 是逆算法，保留其确定与待优化电流块、Fourier 基数、二阶段参数和原停止规则，作为独立外层 |

共用原方程的精确 CBS 对照可用 $P$ 将目标域嵌入同一个循环卷积 $\mathcal G$，$G=P^T\mathcal G P$，$X_e=PXP^T$。在扩展域 $E=F_e+\mathcal G X_e E$ 上取人工背景吸收 $\alpha>0$，

$$
Q_\alpha=(I-i\alpha\mathcal G)^{-1},\qquad
E=Q_\alpha F_e+(Q_\alpha\mathcal G)(X_e-i\alpha I)E .
$$

$Q_\alpha\mathcal G$ 可逐 Fourier 点算 $3\times3$ 小块。使用原 CBS 的向量更新形式 $\Gamma=i(X_e-i\alpha I)/\alpha$（标量各向同性的归一化写法），更新的迭代矩阵为 $I-\Gamma+\Gamma Q_\alpha\mathcal G(X_e-i\alpha I)$。收费包括构造、扩展域响应、驻留和原域审计。循环嵌入可能不保原论文吸收 Green 的耗散性质，奇异或不收敛照实保留。原合同使用人工复背景的横向、纵向 Green 分量和原边界模型。共同合同用同一个 $G$、物理边界和真残差评价，可验证两种实现分别走通。 [Krüger–Brenner–Kienle](https://doi.org/10.1364/OE.25.025165) · [Vettenburg–Horsley–Bertolotti](https://doi.org/10.1364/OE.27.011946)

CIE-I 中 $\xi=\beta X(I+\beta X)^{-1}$ 与固定材料实移位 $R_{\beta I}=\xi/\beta$ 有直接等价关系，能区分收益来自实移位、迭代方法还是逆更新。原论文合同先复刻有耗涂层立方、四个介电常数递增的立方、空心立方与双棒，保留其 Fourier 基数 6→10、示例所用 $\beta=6\to1$ 及电流系数相对变化停机。共同合同再换相同观测、网格、物理材料边界、先验资讯和预算，各候选转回物理 $X$，重新解原 Maxwell 得到预测。保留原文辅助变量目标，也报告其解出的原方程状态残差、材料及外推误差。 [Zhong–Xu，2019](https://www.mdpi.com/2313-433X/5/2/27)

### 显存和时间模型

$a=n^3$ 个胞元，三个场分量，填充到 $V=(2n)^3$，批宽 $b=4$。六谱用顺序 xx、xy、xz、yy、yz、zz。CuPy 中内存布局为连续的 $[b,3,2n,2n,2n]$，同一个复数到复数 cuFFT 计划做正、逆两次。频域一次并矢乘在寄存器先读出三个分量，再覆写三个输出。一次逆变换归一化并裁回目标域。伴随取系数的共轭转置，随后用 CPU FP64 做前向/伴随内积和小域直接卷积核查。先量原位计划的实际工作区，再测下列预算。

| 单频 FP32 / complex64，MiB | $24^3$ | $32^3$ |
|---|---:|---:|
| 六个谱数组 $48V$ 字节 | 5.06 | 12.00 |
| 一组原位填充场 $24bV$ 字节 | 10.13 | 24.00 |
| GMRES(24) 的 25 个批向量 $25(24ba)$ 字节 | 31.64 | 75.00 |
| 另 10 个未填充批工作向量 | 12.66 | 30.00 |
| 通用 $X$ 与 $A^{-1}$ 两组 $3\times3$ 块 | 1.90 | 4.50 |
| 上述小计，计划工作区另加 | 61.38 | 145.50 |
| 单计划文档最坏工作区 $8(24bV)$ 字节 | 81.00 | 192.00 |
| 这套布局的保守小计 | **142.38** | **337.50** |

119/282 MiB 对应旧模型的双缓冲和短向量预算。这里明确装入 GMRES(24) 的基底，右预条件固定时重用基底，不存第二组 25 个预条件向量。分频流式处理，频率内才保留状态和虚拟接收场。计划按 $(n,b,\mathrm{dtype})$ 缓存，按顺序执行；并行执行的计划工作区不可重叠。FP64 审计若 $b=1$，一份双精度核、一个原位场和一套保守工作区的额外小计约 55.69/132.00 MiB，另加双精度小向量、框架占用和物理端口数组。6 GiB 对照 NVML 设备实际峰值，另列 CuPy allocated、reserved 和外部占用。GPU 以实际 laptop 机型、功率和载荷记录为准。 [NVIDIA cuFFT](https://docs.nvidia.com/cuda/cufft/index.html#fourier-transform-setup) · [NVIDIA RTX Laptop 规格](https://www.nvidia.com/en-in/geforce/laptops/compare/)

旧的带宽和 FFT 流量模型给批宽 4 的单次 apply 1.1–2.7 ms 和 2.6–6.2 ms。20 个批 MVP 的 FFT 部分约为 22–54 ms 和 52–124 ms。FFT 每次启动 12 个正变换和 12 个逆变换（两次批计划调用）。这两段估计不含 Arnoldi 正交化、点积和同步、RHS 停机不齐、频率切换、端口读写或 FP64 校验。一个批处理含 4 个单列 MVP。末批同时记录有效列数和实际执行的填充列数，不能把两者混同。

### 执行顺序和计费

1. **先量内核。** [bench_dyadic.py](bench_dyadic.py) 用 CuPy 原位批 FFT，带 10 次预热、100 次采样。用已归一化的同一六谱文件或固定随机谱分别跑 $n=24,32$ 和 $b=1,4$，正反算分开。用 CUDA event 量设备和同步后的宿主计时量墙钟，报 p50/p95、计划/第一次启动、内存。固定随机谱仅量布局，可传入真实已审核的六谱。同机测最终流程前记录型号、驱动、功率、温度和竞争任务。
2. **再量状态与切线。** 复用已有局部积分的三分量 Green 构造、独立 Mie 或细网参考以及已保存的 TE/3D 端口合同。主矩阵为峰值 $\varepsilon'=5,8$，$\tan\delta=0,.05$，$D/\lambda_0=1.5,2.5$，$n=24,32$。单一均匀球是理论阴性控制。主测两种以上独立异质几何，例如偏心空腔加高介电壳，带尖角的不对称复合体。每件材料把两个频点/电尺寸、两种损耗及两种网格当配对条件。统一 Green 自项、近邻积分、初场和原始停机。每列状态和切线单独核验 $\|b-MJ\|_2/\|b\|_2\le10^{-5}$。FP32 循环的快速残差用于控制，重启时或退出时用独立建立的 FP64 原算子、$X,F$ 重算。停滞时用 FP64 残差作右端重新求校正，必要时切到 FP64 并计时。一个上转型的 FP32 频谱不能作为 FP64 残差基准。
3. **给强散射网格独立核查。** 当网格边长刚好等于 $D$，$D/\lambda_0=2.5$、$\varepsilon'=8$ 时，两个粗网分别只有约 3.4 和 4.5 个胞元每介质波长。更大的反演盒还会降低这个数。粗网相同真残差足以比较内解，独立 Mie、不同类型细网或网格收敛才支持电磁精度。至少为最强对比度复查细网，并把粗网候选重新求得的物理端口读数与参考配对。
4. **最后接 DBIM–LM。** DBIM 用当前的全波场更新材料灵敏度，LM 用阻尼限制更新。先将同一组材料轨迹和状态/切线右端重放，再真实跑外层直到等质量或到共同时间上限。各臂除内解和显式互易消融外，保持材料表示、初值、正则和扫描顺序一致。在不预读测试数据的前提下，用开发集冻结加速器选择。计实际拒步、切线、接收场、前向审计、校准、启动和传输，另列冷/热墙钟。用单列 MVP、批调用和 FFT 次数三列，给等墙钟、等 MVP、达到同误差耗时和失败保留表，按物体汇总并轮转顺序。
5. **用互易等式检查减少的是哪类求解。** 若 $G^T=G,\ X^T=X$，且收波算子 $S=C F_v^T$，其中 $F_v$ 是把接收模式虚拟成发射得到的入射场，已知因子 $C$ 包括归一化，则 $S M^{-1}=C E_v^T$，$E_v=(I-GX)^{-1}F_v$。于是 $\delta Y=C E_v^T\,\delta X E$，用缓存的场做向量乘和伴随，无需为每个 LM 内步另解全波。若没有 $E_v$，求得它的额外发射 RHS 要入账。收到的真实波只用于拟合或离线评分，创建虚拟发射所需的是几何和仪器模式。Fresnel 可按互易把 36 个赤道接收模式作为预测用虚拟照明，以同一组状态预测两种极化，前提是使用匹配归一化。真实物理反向测量只能在 PP 中已测的端口对上做自检。所有强基线享有同一布局转置与缓存。做「无/有虚移位」×「通常线性求解/互易缓存」的配对消融。比较 $Jv$ 和 $J^Hw$ 时遮挡掩码在观测端明确应用。GPU 只存一频或少数频率场，不显式构造 13 频的全体素 Jacobian。
6. **裁决 2–4 倍。** 先看无/有虚移位在相同互易后端下的实测比，再看整体相对于最强共同合同基线的比。若可加速的部分占旧墙钟 $p$，该部加速 $s$，新开销除以旧墙钟为 $o$，端到端比为 $1/[(1-p)+p/s+o]$。例如 $p=0.8,\ o=0$，2 倍需要该部分 2.67 倍，4 倍需要 16 倍。速度到相同原残差、合成材料及封存复波精度才算赢。一档没到等质量就保留为超时或失败。四倍给逐物体、网格、频率和材料适用范围。已发生的 CPU 复算不支持把 2–4 倍当作先验结果。

推荐接口如下。第一、第二行已有实际入口，后续全波运行器是脚本架构。需要结合现有代码实现。

    shift_probe.py <frozen-witness.npz> --output <cpu-replay.json>
    bench_dyadic.py --n 24 --batch 4 --spectrum <six-spectra.npy> --output <gpu-micro.json>
    build_cases    -> geometry, X, incident, receiver, reference, observed-mask
    replay_states  -> identical state/tangent RHS, same Green, solver stats and physical residual
    invert         -> one material trajectory, original audited candidates and wall/MVP ledger
    predict        -> requested index, sealed complex spectrum, candidate and calibration identifier
    score          -> offline join by original keys, field/shape/errors and paired timings

## 3. Fresnel 3D 原始数据到盲预测

### 已核对的归档

实际下载的是 IOP 2009 年原测量论文的 [正式补充数据](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data)。四件靶标各有 PP、TP 两份文件，已读通 8 份。每份 45,927 行，等于 21 频 × 每频 2,187 条真实几何记录。81 个发射、36 个可能的接收位置，在每个源实际保留 27 条接收几何。每行保存三个几何角、GHz 频率，随后是入射、总场、官方散射复数各一对。PP 的官方散射严格零值按测量论文作饱和缺测，TP 保持全部存在的行。对比分包时，三件测试靶都基于这些原行号和状态标记。原始复波留在评分端和各自授权的输入包。 [数据版定义和饱和规则，§5](https://doi.org/10.1088/0266-5611/25/2/024001)

| 测试靶 | PP 拟合 13 频 | PP 5.25 GHz | PP 7.50–8.00 GHz | TP 对应三组 |
|---|---:|---:|---:|---:|
| TwoCubes | 28,107 | 2,151 | 6,534 | 28,431 / 2,187 / 6,561 |
| Cylinder | 28,037 | 2,151 | 6,506 | 28,431 / 2,187 / 6,561 |
| CubeSpheres | 28,081 | 2,151 | 6,519 | 28,431 / 2,187 / 6,561 |

文件内发射方位角为 $0,40,\dots,320^\circ$，数据几何页和论文写的是 $20,60,\dots,340^\circ$。用文件坐标作为唯一通道键，保留标称文档和原始值的差异。若要对齐实验室或 CAD 绝对方向，用 TwoSpheres 标尺核验文件到实验室的共同旋转，不能从测试靶形状反推变换。正反向记录齐全、未标饱和的 PP 赤道互易通道对，TwoSpheres 每频有 27 对，Cylinder 为 18–27 对。它们可用于实际相位核验。 [文件审计](fresnel_file_audit.json) · [官方几何页](https://www.fresnel.fr/3Ddatabase/parameters.php)

### 只从校准靶得到仪器参数

- 定义 $\theta$ 为绕 $z$ 轴的方位角，$\phi$ 为从 $+z$ 量的极角，$u=(\sin\phi\cos\theta,\sin\phi\sin\theta,\cos\phi)$，$\hat e_\theta=(-\sin\theta,\cos\theta,0)$，$\hat e_\phi=(\cos\phi\cos\theta,\cos\phi\sin\theta,-\sin\phi)$。源位于 $1.796u_s$ m，平面波传播方向为 $-u_s$。模型以 $e^{-i\omega t_\mathrm{time}}$ 记相量，入射为 $\hat e_{\!p,s}\exp(-ik u_s\cdot r)$，出射 Green 用 $\exp(+ikR)/(4\pi R)$。接收 $\phi_r=90^\circ$，$\hat e_{\phi,r}=-\hat z$。接收先用实际距离的 dyadic 投影，和含有同一参考面的远区公式互检。实现若对 VNA 文件取共轭，要对相关复数列、增益、参考相位和预测统一处理一次。
- 用 TwoSpheres 空场的已知传播距离与相位斜率、已知双球在多个角度的复场共同确定是否取共轭、天线极化符号、参考延迟和坐标旋转。用作者 Fig. 4 的方位和同一文件角度，50 mm 是每球直径，$\varepsilon_r=2.6$。双球参考用收敛核验的多球 T 矩阵或独立细网矢量解，包含球间多次散射。先用独立单球 Mie 核对归一化。幅相 calibrator 采用最小结构，例如每个有证据的仪器分组和平滑频率的复增益加一个参考延迟。用独立标准角度留出核查。空场大读数可做时延、幅相稳定性和符号检查。绝对散射增益由已知散射标尺固定。
- 若 $z$ 是已知标尺计算的单位复波、$y$ 是实测差波，方向消除和相位规则确定后可拟合 $a=z^H W^H W y/(z^H W^H W z)$。PP、TP 的仪器幅相映射只从标准和空场学到。若尝试解释通道泄漏，只试一个固定低维项 $y_\mathrm{TP}=a_\mathrm{TP}z_\mathrm{TP}+\ell z_\mathrm{PP}$，用标准角度的两列秩和独立验证判可识别性。一个实际接收极化无法把完整 Jones 矩阵从这套数据里分离出来。检测互易时先统一参考面、方向和归一化，只比较 PP 中真有两方向的同模端口，使用代数转置。TP 的反向量是 $\theta$ 接收，不在原文件里。
- 噪底使用同组重复空场，成对差除以 $\sqrt2$ 估计一条复波的噪声，按极化和频段固定复 RMS 或实虚协方差。若目标散射是两次读数相减，传播两侧的方差和可估计的相关项。当前 8 个文件提供伴随每个通道的入射、总场和官方散射，没有可单独识别的同工况重复空场归档。独立噪底缺失时，报绝对复 RMS，标准留出误差可作为仪器/模型偏差尺度，字段标为参考不确定度。Cross 极化有可能主要是噪声或天线漏极化。其微弱信号不能通过删除低幅通道来改善分数。
- 主实验同时定义两个可审计观测版本。**自行标定版**使用原总场减其配对的空场，仅离线构造这条差波，拟合脚本只收到合法 PP 波。所有增益、频率响应、极化泄漏和权重只由 TwoSpheres 估计，不用任何测试靶的空场做再拟合。失效时保留未校正漂移的后果。**官方版**直接用已发布散射复波，作者先用目标测量修正了漂移，然后用 70 mm 金属单球 Mie 作了绝对标定。官方版适于横向复现，不能代替独立原始标定的证据。正式稿用来源名称明确写清校准范围。 [Geffrin–Sabouroux，§3–5](https://doi.org/10.1088/0266-5611/25/2/024001) · [Eyraud 等，极化校准](https://doi.org/10.1029/2008RS003836)

### 频率、极化、评分和对照

1. **用 TwoSpheres 作标准。** 它不是三件测试中的一个。允许另外报告它在没用于仪器拟合的角度上的校准误差。主分析允许标尺扫全频，此时带外指未知目标材料从未使用这些测量，即使仪器在该频率已由独立标尺标定。若需要仪器也外推，加一条限制更强的同素材方案，标尺只在 13 个拟合频率拟合平滑增益和时延，明确报告额外的校准不确定性。
2. **只解 13 频的 PP。** 输入频率为 4.00:0.25:7.25 GHz 去掉 5.25 GHz，极化只有 $\phi\to\phi$。三件目标都用同一个材料参数规则、初始化、盒和损耗/色散先验。一个可落地的共同先验是频率共享的 $\varepsilon'$ 与非负电导率，虚部随 $1/\omega$ 变，另以开发集确定是否需要简单色散模型。严格禁止每频单独调未知材料来冒充外推。3.00–3.75 GHz 从主盲测留作未使用。若附加方向留出，按物理互易端口对分组，不能放一方向拟合、反方向评分。
3. **封存五个盲分组。** 拟合频率的 TP 专测换极化。5.25 GHz 的 PP、TP 分报带内和带内加换极化。7.50、7.75、8.00 GHz 的 PP、TP 分报带外和带外加换极化。最重要的是最后一组的逐频 TP 复波，包含绝对幅度与相位。反演端只拿到拟合波和预测请求的几何键。评分端才持有测试复数和饱和掩码。所有方法的检查点、校准模型、频率规则、计时前缀和复波预测封存后，一次性解封评分。后续调参所得改进要注明已接触这批数据。
4. **按原键算误差。** 主报告 $\|\hat y-y\|_2/\|y\|_2$、绝对复 RMS、零散射预测器的误差和正相位验证。噪声有独立估计时，再报告 $\sqrt{\sum_i |r_i|^2/\sigma_i^2\,/m}$ 或完整协方差白化。若 TP 信号极低，相对误差须和绝对 RMS、零预测器、标准不确定度一起看。表给每靶、每频以及组聚合，三物体等权。频率、角度和极化继续作为同一物体的配对条件。合成体有连续材料 Rel-$L_2$、固定阈值定义的体积 IoU、同色标三切面。实物如只有公开名义尺寸，图和体积/剖面可标注为名义参考，主裁决依靠留出复波。8 GHz、125 mm 公共盒内，Cylinder 用 $24^3/32^3$ 只有约 4.1/5.5 个胞元每介质波长，主 3D 预测结果须配细网审计。Fresnel 只有散射观测，不能验证主动负载干预本身。
5. **在同一硬件和同一合法数据上重跑。** 主线为经典 3D DBIM–LM 的最强合法设置、加速后端、3D FFT-CIE-I，共有数据、互易前端、材料盒和同墙钟预算。另复现 Yu–Yuan–Liu 已发表的 Fresnel 多频 DBIM–BCGS，与 Chaumet–Belkebir 的 CG–coupled-dipole 按原文合同对照。其历史图和本文数字基于不同输入和停机。Chaumet–Belkebir 在 7 GHz 对已知 TwoCubes 几何报同极化 8% 与跨极化 44% 的误差（测量与其参考正演的差），并报告 Cylinder 反演发散。该数字同时包含测量和模型偏差，作为现实参照，不等于当前噪声标定或同墙钟成绩。另加已在四件实物上使用互易状态复用的块式正演/逆解作加速检查，避免把已有互易布局算作新收益。 [Yu–Yuan–Liu](https://doi.org/10.1088/0266-5611/25/2/024007) · [Chaumet–Belkebir，表 1 与 §4.4](https://www.fresnel.fr/perso/chaumet/articlepdf/Chaumet_IP_09.pdf) · [已发表的 Fresnel 互易与块求解](https://doi.org/10.3390/s20216282)

### 已有入口

[fresnel_split.py](fresnel_split.py) 可从官方 IOP 页面解析临时下载链接，核对格式和角度，保存 [实际文件审计](fresnel_file_audit.json)。它把 TwoSpheres 标准包、三件测试的留出波和原始档保存在离线端。在线目录只含三件目标的 PP 拟合波和预测键。用单独进程或机器只传在线目录和冻结校准产物。双方用同一键 $(f_{\mathrm{MHz}},\theta_s,\phi_s,\theta_r,p)$。仪器模型若需乘校准增益，先将封存预测转到该观测包的同一计量单位，再调用评分器。

    python fresnel_split.py --fetch --raw /custody/raw --audit /custody/file-audit.json \
      --online /fit-input --vault /custody/scorer --observation raw_difference
    python fresnel_score.py --design /fit-input/target-01_predict_keys.npz \
      --predictions /sealed/target-01-prediction.npz --held /custody/scorer/target-01_held.npz \
      --observation raw_difference --output /custody/target-01-scores.json

预测 NPZ 需要同序的 “keys” 和一条复数 “waveform”。[评分代码](fresnel_score.py) 不会用方法自己删减后的通道集合打分。独立噪声 NPZ 可选，频率和极化键为 “frequency_pol”，其复 RMS 为 “complex_rms”。在正式测量流程中，GPU state/DBIM/CIE-I 适配、标尺物理求解和速度实测仍需完成。本页的实际归档审计、CPU 回放和 B1 原论文均可交给另一个 Chat 复核。 [Port–Maxwell 既有论文与结果对照](https://raw.githubusercontent.com/migodam/b1-probabilistic-maxwell-imaging/main/research/port_maxwell_revision/comparison.html)

