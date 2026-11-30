# 300 步 DR 的鉴别实验与 8λ 满支持正演

**在单个 8λ、128² 的满支持云状介质上，五点有耗 Helmholtz 预条件使原无损卷积正演在 43 次 GMRES 内步达到 \(7.79\times10^{-9}\)，同一稀疏因子的伴随在 45 步达到 \(7.18\times10^{-9}\)。** 在相同的 192 步上限内，单位预条件残差为 .02941，本文明确定义的常均值周期近似为 .10799。把同一云状介质的峰值从 8.05 提到 16.07 后，五点在 192 步仍未合格，而四阶轴向九点达到前向 62 步、伴随 65 步合格。此次 Mac 单线程见证包含 1 个斜入射源、1 个接收型体源、1 个独立云形与成对的两个材料幅值。原任务的大尺度成像与多材料资格仍按封存压力输入、各源原残差、材料与端口评分决定。

对于低频 DR，零成本的首要鉴别是检验首步的精确恒等式，然后用同一批付费审计材料区分选点、时间与真正的轨迹变化。旧 R13 的原生 300、900 步前缀已经分别给出 17/48、23/48 件高质量且零失控，历史与本轮的初始化、预算和审计位置不同。[历史前缀重算](ASTRA_REPAIR_THEORY_ZH.md) · [本轮冻结合同](FROZEN_ZH.md)

## 一、从一个投影的恒等式分开五种 DR 失败原因

本轮辅助状态写成 \(z=(x,q)=(J/s,E)\)，固定 \(s=6\)。\(P_C\) 最小化到所有源共享实盒材料 \(sx=mq\) 的距离，\(P_A\) 联合投影至 \(q=B+sG_0x\) 与实际掩码下的单个训练数据噪声球。当前程序每次先计算 \(c_k=P_C z_{k-1}\)，再计算 \(a_k=P_A(2c_k-z_{k-1})\)，最后 \(z_k=z_{k-1}+a_k-c_k\)。第 \(k\) 次回执中的材料来自 \(c_k\)。

若 \(z_0\) 是 \(m_0\) 的已合格原正演，\(J_0=m_0E_0\)，则

\[
P_Cz_0=z_0,\quad c_1=z_0,\quad a_1=P_Az_0,\quad z_1=a_1.
\]

全暗像素上材料可以并列，但输出场的等式依然成立。每次 \(P_C\) 可独立验 \(s x_c=m_c q_c\)。每次 \(P_A\) 可验 \(q_a=B+sG_0x_a\)，以及 \(||M_sS(sx_a)-Y||_F\le\delta\)。当无球图投影 \(x_f\) 越界且可行集合有内部时，应使球等号成立，各源应共享一个非负乘子 \(\mu\)。对第 \(j\) 源，令 \(H=I+s^2G_0^*G_0,\ T_j=sM_jS\)，则

\[
H(x_{a,j}-x_{f,j})+\mu T_j^*(T_jx_{a,j}-Y_j)=0.
\]

逐步保存 \(c_1,a_1,z_1,c_2\) 或其相对差、球等式、KKT 残差和逐源原方程残差，可以在两步内检查反射顺序、源维、共轭、物理因子 \(s\) 与索引。如果只改变材料采样相位，\(P_C z_{k-1}\) 与 \(P_C z_k\) 可在同一状态轨迹上各保存一次。若交换两个非线性投影的顺序，则必须实际另跑并计费。[当前投影与循环](repair_dr.py)

|待区分的原因|最小配对历史或实验|足以支持的判读|
|---|---|---|
|反射顺序、倍率或数值实现|对同一公开 \(m_0,\delta\)、相同精度的 CPU 参考和 CUDA 路径用上述两步指纹。再比较第 50 步的 \(m,J,E\)|首个违反原约束或参考的算子确立优先修复位置。仅凭末端材料 L2 无法定位数值故障|
|初始化|固定同一精度、半径、步序、审计与 900 上限，分别从合同零裁剪 \(.02\) 与公开均匀 \(.10\) 的原正演启动|只有该可控差异时，材料与真实端口轨迹的变化可归于初始状态。现 cold DR 取公开 \(.10\)，必须明确标记。另一个 warm 路径预先花费 150 步 CIE|
|噪声球与截断|与上述两起点配成 \(2\times2\)。同一条路径对照正式公开 \(\delta_{\rm archive}\) 和仅从 \(S,Y\) 估计的 \(\widehat\delta\)，四臂共用同一原测量与掩码|两种起点的半径作用若反向，报告交互。实际记录半径、各源截断秩、首步乘子、球可达底线、实际球残差和回退路径|
|在线选点或记录相位|每条路径只跑一次并保存每个已付检查点的材料及原 \(\Phi\)。在前 300 步内比较同一组的最小真实 \(\Phi\)、终点和原历史的共同检查点集合；若特定时间点缺失，重放该点并记实际审计|可说明同一材料池、同一预算上的选择差异。真值最优池上限只作离线诊断。若后续新增审计，更密的池要单独计费|
|搜索时间|同一次从 300 继续到 900，不重启辅助状态；对两段分别取截止前合格的原 \(\Phi\) 最小值，并对照共同时钟前缀|后续能产生新材料时，可检验 300 是否过早。扩大物理池保证原目标单调，不保证材料 L2 同步改善|

固定合成结果只有 72 件。新选择可先在独立开发几何和噪声种子上冻结，随后对原 72 件整体封存、离线评分，标记已有曝光史。线上以相同原 \(\Phi\) 选已合格的材料。最简预算修复为所有合法低频观测固定运行 900 次 DR，以相同起点、半径和每 50 步审计同 300 前缀比较。两种日程不等价于同耗时，需保留实际投影数、稠密解 RHS、设备和墙钟。若要保留提出的新 AVL 贡献，应给相同 DR 控制及其独立费用。

本轮实现还有两个可直接从代码核对的边界。丢弃的白化接收奇异向量若属于数值尾端，其对应 \(U_{\rm off}^*T_jx_f\) 可能是小非零量。预存的 \(\|U_{\rm off}^*Y\|^2\) 是严格零模才具有的固定球底线，可用真正输出的 \(T_jx_a-Y\) 检查其影响。底线等于半径平方时，理论上可用正谱上的伪逆解到达切边；代码当前以 \(\ge\) 返回不可达。另在 warm 路径，已有最优初始材料在 warm 末尾重审，最早入池时刻应保留实际原编号。若原半径缺失，当前 control 会采用估计值，需按实际半径来源归类。[DR 实现](repair_dr.py)

谱门还需比较具体判据。对 Gram 特征值设相对阈值 \(32\epsilon n\)，用奇异值重写必须设 \(\sqrt{32\epsilon n}\)。当前程序在白化矩阵奇异值上直接设 \(32\epsilon n\)。24² 双精度两者分别约 \(2.0\times10^{-6}\) 和 \(4.1\times10^{-12}\)。能否影响最终原 \(\Phi\) 要实测实际秩、球内投影与相同输入下的输出变化。

### 只用训练端口的有限样本噪声半径

现估计器将接收奇异值低于 \(\epsilon_{64}^{1/4}\sigma_1\) 的左奇异向量记作 \(U_t\)，有 \(d\) 个复数投影、总计 \(N\) 个已观察复通道。若尾模真实信号可以忽略且复白高斯噪声共方差，正交投影后的两部分能量 \(U/\sigma^2,V/\sigma^2\) 独立且服从 \(\mathrm{Gamma}(d,1)\) 与 \(\mathrm{Gamma}(N-d,1)\)。因此同一批观测上有

\[
U/(U+V)\sim\operatorname{Beta}(d,N-d),\qquad
\delta_{\rm B}=\frac{\|U_t^*Y\|}{\sqrt{F^{-1}_{\mathrm{Beta}(d,N-d)}(.01)}} .
\]

当 \(0<d<N\)，此半径在上述模型下恰有 99% 覆盖；\(d=N\) 时直接取观测尾范数，\(d=0\) 时该估计无依据。当前实现是 \(\|U_t^*Y\|\sqrt{F^{-1}_{\Gamma(N,1)}(.99)/d}\)，将同批估出的噪声幅值代入已知噪声公式。两种半径的比在 \((N,d)=(288,120),(576,324),(288,162)\) 时分别为 1.02065、.99749、.99834。这一代数给出可以事先冻结的单因子控制，不能预支材料成功率。真实散射残留、跨网格误差或相关接收噪声会破坏上述 99% 解释。

## 二、所有非零材料都保留的 8λ 线性求解

### 优先检查同时求解的源数和实际重启长度

当前实现从 192 MiB 的 Arnoldi 基预算计算 \(m_{\rm actual}=\min(m_{\rm request},n,\lfloor B/(n n_s b)\rfloor-1)\)。complex128 每元素 16 字节。128²、12 个未解源时实际最多 63 个方向，256²、12 个未解源时只剩 15 个。256² 分三源一批可用 63，分两源可覆盖请求的 80；128² 分六源可覆盖 80。各源原物理独立。可从共同零初态和总矩阵向量预算比较全源同时与小批的原残差，分别计真实源 RHS、批次数、自然墙钟和显存。[实际 Krylov 裁剪和收敛判据](krylov_pressure.py)

### 稀疏辅助 Helmholtz

原方程 \(A J=XB\)，\(A=I-XG_0\)，\(X=\operatorname{diag}(m)\)。对均匀方格上的盘元脉冲，离源的 \(G_0\) 等于二维 outgoing 点核乘以 \(c\,k^2h^2\)，其中

\[
c=\pi(a/h)^2\,\frac{2J_1(ka)}{ka}.
\]

连续恒等式 \((\Delta+k^2)(iH_0^{(1)}(kr)/4)=-\delta\) 提供 \(G_0\approx-c k^2 L_0^{-1}\) 的数值近似。取实对称五点 Neumann 差分 Laplacian \(D_h\)，边缘面数的对角矩阵 \(N_b\)，在单位为 \(L\) 的区域中定义

\[
L_0=D_h+(k+i/L)^2 I+i(k/h)N_b,\quad L_m=L_0+c k^2X,\quad \mathcal M^{-1}=L_0L_m^{-1}.
\]

此处次序来自 \(I+c k^2 X L_0^{-1}=L_m L_0^{-1}\)，适用于电流变量。固定的 \(1/L\) 是辅助算子里跨一盒的一次 e-fold。两个稀疏矩阵满足 \(\operatorname{Im}_H L_\bullet\succeq(2k/L) I\)，从而 \(\sigma_{\min}(L_\bullet)\ge2k/L>0\)。辅助预条件可逆，严格保存外层方程解；实际收敛率仍需实测。固定 \(m\) 在内存中只需一次 \(L_m\) 稀疏 LU，可服务所有发射 RHS 和 \(\mathcal M^{-H}=L_m^{-H}L_0^H\) 的伴随作用。改变材料重新建因子或明确记录此前因子仅作有意冻结的预条件。右预条件 GMRES 始终回到精确原盘元 \(A\) 或 \(A^H\) 逐源验收。[原盘元与无损梯度](MATHEMATICS_ZH.md)

### 支撑核心与互易伴随

已有精确 support-LU 仅消去 \(m_i=0\) 的格点；满支持大于内存上限将返回无此解法。若大部分像素的数值很小，设 \(C\) 为当前材料公开选出的较大格点，\(H\) 为其余。用 \(M=I-X_CG_0\) 作预条件，其作用为

\[
(M^{-1}v)_H=v_H,\quad
(M^{-1}v)_C=(I-X_C G_{CC})^{-1}(v_C+X_C G_{CH}v_H).
\]

在外层真实 \(A\) 的作用中全部 \(m_H\) 继续传播。仅缩小核心不能保证快速收敛；可量 \(\|M^{-1}\|\|X_H\|g_{\max}\)，若严格小于 1，则该范数上界才足以给出 Neumann 收缩。核心接近谐振时可很大，晶格填满高材料时可优先试稀疏 Helmholtz。单精度核心因子配原双精度残差迭代改进时需把内部容差和重建开销入账；如果内部步数随 RHS 变化，应使用 flexible GMRES 或固定线性预条件。[现有精确非零支撑 LU](fine_solve.py)

任意复体源 \(b\) 的伴随可以复用正演。实材料与复对称 \(G_0^T=G_0\) 给出

\[
j=A^{-1}X\overline b,\qquad \lambda=b+\overline{G_0j},\qquad A^H\lambda=b.
\]

因而无需除以任一弱或零材料像素。若子正演残差 \(r_j=Aj-X\overline b\)，有精确误差传播 \(A^H\lambda-b=\overline{G_0r_j}\)。取 \(g_{\max}=\max_\xi |\widehat K_0(\xi)|\) 为实际裁剪卷积的上界，即可将前向相对容差定为 \(\tau_f\le\tau_a\|b\|/(g_{\max}\|Xb\|)\)；若 \(Xb=0\)，\(\lambda=b\)。最终直接计算原伴随残差。

另一个具有可逆性保证的辅助算子适用于非负实材料。置 \(W=\sqrt X\)，\(H=I-WG_0 W\)，先解 \(Hz=WB\) 并恢复 \(J=Wz\)。若原离散核满足 \(\operatorname{Im}_H G_0\succeq0\)，则 \(\operatorname{Im}_H H\preceq0\)。对 \(\eta>0\) 有 \(\sigma_{\min}(H-i\eta I)\ge\eta\)。该有耗作用可用于预条件，最外层仍验原 \(A\)。其内部若也需要迭代，应与稀疏因子在实际 RHS 数下比较，并完整计入内层 Green 动作。

### Mac 单线程全网格见证

单位方域，128×128，\(k=16\pi\)，\(a=h/\sqrt\pi\)，盘元自项与离元的 Hankel 核按本轮合同，以零扩展精确卷积。下式在 16,384 格均严格为正，范围 .0400069–8.05291。

\[
m(x,y)=.04+8e^{-[(x+.12)/.19]^2-[(y+.05)/.24]^2}
         +6e^{-[(x-.14)/.15]^2-[(y-.16)/.12]^2}.
\]

前向取 \(.37\) 弧度的平面波；伴随体源取 \(H^{(1)}_0(k\|r-(1.3,-.75)\|)\)。相同 complex128、零起点、GMRES(48) 最多四个周期。常均值周期对照显式用最短环绕距离组成同尺寸核和 \(\bar m\)，因此是本次独立见证中定义的比较臂，不能据此报告已经跑过生产版 CUDA 循环预条件。

|动作|GMRES 内步|逐源原残差|首次运行解算墙钟|
|---|---:|---:|---:|
|原前向，单位预条件|192|.0294103|.404 秒|
|原前向，常均值周期预条件|192|.107987|.526 秒|
|原前向，五点稀疏预条件|43|\(7.79\,10^{-9}\)|.190 秒|
|原伴随，五点预条件的转置|45|\(7.18\,10^{-9}\)|.166 秒|
|复用正演，子正演相对容差 \(10^{-8}\)|44|伴随 \(1.43\,10^{-7}\)|.181 秒|
|复用正演，收紧到 \(1.325\,10^{-10}\)|56|伴随 \(2.46\,10^{-9}\)|.275 秒，单独复算|

第一次稀疏因子构造另计 .058 秒，\(L,U\) 共 1,233,692 非零项。辅助前向与伴随的内积误差除以两向量范数乘积为 \(1.52\times10^{-16}\)。生产线仍须测跨设备传输和 12 源峰值内存，且需覆盖真实压力材料。本例未运行 256² 细网格造数、材料反演或神经网络。

### 同一云形的高对比边界

保持波数、零起点、发射和 192 步上限，令 $m_{\rm high}=.04+2(m-.04)$，峰值为 16.06581。所有 16,384 个像素仍为非零。最高局部波数按 $kh\sqrt{1+c\max m}$ 估计从约 1.18 升至 1.62，相当于每个最短介质波长从约 5.3 格变为 3.9 格。五点差分沿轴的无量纲符号为 $4\sin^2(\xi/2)$，与连续符号 $\xi^2$ 的相对差随 $\xi$ 增长。保持同一耗散和边界，改用

$$D_{4,1}=D_{2,1}-(h^2/12)D_{2,1}^2,\qquad D_{4,2D}=D_{4,x}+D_{4,y}.$$

实对称性和虚部可逆性界均保留。各坐标方向最远到两个邻格，内部共九个点。完整端口归一和合同卷积自项未修改。

|同一高对比前向，除末行外均为同一源|GMRES 内步|逐源原残差|解算墙钟|
|---|---:|---:|---:|
|单位预条件|192|.0190669|.362 秒|
|常均值周期预条件|192|.0940383|.407 秒|
|五点稀疏预条件|192|$2.17\,10^{-5}$|.871 秒|
|四阶九点稀疏预条件|62|$9.25\,10^{-9}$|.563 秒|
|四阶九点同因子伴随|65|$8.69\,10^{-9}$|.433 秒|

五点建因子 .057 秒、$L+U$ 合计 1,251,362 个非零项；九点分别为 .190 秒和 3,543,843 个非零项。真实压力输入上应保持五点、九点、生产循环预条件三者同阵列同预算对照。若以数值色散作事先可复现的选型，可以固定高电尺寸均用九点，同时在公共低、高介质最高波数条件分别报告费用与不足。

### 重放

以下代码只依赖 NumPy 与 SciPy。可将该 Python 代码段保存为临时脚本，以同一项目 Python 单线程执行。解算墙钟随硬件负载变化。数值合同以实际原残差判定。

```python
import time, json
import numpy as np
from scipy import fft, sparse, special
from scipy.sparse.linalg import gmres, splu, LinearOperator
side = 128
L = 1.
k, h = 16*np.pi, 1/side
a = h/np.sqrt(np.pi)
axis = (np.arange(side)+.5)*h-.5
y,x = np.meshgrid(axis,axis,indexing="ij")
m = (.04+8*np.exp(-((x+.12)/.19)**2-((y+.05)/.24)**2)
         +6*np.exp(-((x-.14)/.15)**2-((y-.16)/.12)**2)).ravel()
n = len(m)
wave = np.exp(1j*k*(np.cos(.37)*x+np.sin(.37)*y)).ravel()
b = special.hankel1(0,k*np.sqrt((x-1.3)**2+(y+.75)**2)).ravel()
def kernel(d):
    d = np.asarray(d)
    ka = k*a
    vals = .5j*np.pi*ka*special.jv(1,ka)*special.hankel1(0,k*np.where(d==0,1.,d))
    return np.where(d==0,.5j*np.pi*ka*special.hankel1(1,ka)-1.,vals)
pad = fft.next_fast_len(2*side-1)
ii,jj = np.meshgrid(np.arange(1-side,side),np.arange(1-side,side),indexing='ij')
embed = np.zeros((pad,pad),complex)
embed[ii%pad,jj%pad] = kernel(h*np.hypot(ii,jj))
kh = fft.fft2(embed)
def G(u):
    return fft.ifft2(kh*fft.fft2(u.reshape(side,side),s=(pad,pad)))[:side,:side].ravel()
def A(u):
    return u-m*G(u)
def AH(u):
    return u-np.conj(G(m*np.conj(u)))
jj,ii=np.meshgrid(fft.fftfreq(side)*side,fft.fftfreq(side)*side,indexing="ij")
circ = 1/(1-m.mean()*fft.fft2(kernel(h*np.hypot(ii,jj))))
def P(u):
    return fft.ifft2(circ*fft.fft2(u.reshape(side,side))).ravel()
def PH(u):
    return fft.ifft2(circ.conj()*fft.fft2(u.reshape(side,side))).ravel()
e = np.ones(side)
dg = -2*e.copy(); dg[[0,-1]] = -1
d1 = sparse.diags([e[1:],dg,e[1:]],[-1,0,1],format='csc')/h**2
eye = sparse.eye(side,format='csc')
D = sparse.kron(d1,eye,format='csc')+sparse.kron(eye,d1,format='csc')
faces = np.zeros((side,side)); faces[[0,-1],:] += 1; faces[:,[0,-1]] += 1
I = sparse.eye(n,format='csc',dtype=complex)
L0 = D + (k+1j/L)**2*I + 1j*k/h*sparse.diags(faces.ravel(),format='csc')
cell = np.pi*(a/h)**2*2*special.jv(1,k*a)/(k*a)
Lm = (L0+cell*k*k*sparse.diags(m,format='csc')).tocsc()
t0 = time.perf_counter()
fac = splu(Lm)
factor_time = time.perf_counter()-t0
def M(u): return L0@fac.solve(u)
def MH(u): return fac.solve(L0.getH()@u,trans='H')
def solve(name,op,rhs,pre,tol=1e-8):
    iterations = []
    def collect(r): iterations.append(float(r))
    t0 = time.perf_counter()
    P = LinearOperator((n,n),matvec=lambda z:op(pre(z)),dtype=complex)
    v,info = gmres(P,rhs,rtol=tol,atol=0,restart=48,maxiter=4,callback=collect,callback_type='pr_norm')
    sol=pre(v)
    err=np.linalg.norm(rhs-op(sol))/np.linalg.norm(rhs)
    print(json.dumps({'arm':name,'true_relative':err,'inner_steps':len(iterations),'return':info,
                      'solve_s':time.perf_counter()-t0,'residual_by_cycle':[round(x,10) for x in iterations[47::48]]}),flush=True)
    return sol
print(json.dumps({'M_scalar_range':[m.min(),m.max()],'nonzero':np.count_nonzero(m).item() if hasattr(np.count_nonzero(m),'item') else int(np.count_nonzero(m)),
                  'sparse_factor_s':factor_time,'factor_nonzeros':fac.L.nnz+fac.U.nnz}),flush=True)
solve('identity forward',A,m*wave,lambda v:v)
solve('constant mean periodic forward',A,m*wave,P)
solve('PDE forward',A,m*wave,M)
adjoint=solve('PDE direct adjoint',AH,b,MH)
jf=solve('PDE reciprocal forward',A,m*b.conj(),M)
back=b+G(jf).conj()
print(json.dumps({'reciprocal_adjoint_original_residual':float(np.linalg.norm(AH(back)-b)/np.linalg.norm(b)),
                  'direct_reciprocal_difference_over_direct':float(np.linalg.norm(back-adjoint)/np.linalg.norm(adjoint))}),flush=True)
tau=1.e-8*np.linalg.norm(b)/(np.abs(kh).max()*np.linalg.norm(m*b))
jf=solve('same-factor reciprocal, adjusted tol',A,m*b.conj(),M,tol=tau)
back=b+G(jf).conj()
u=(x+1j*y).ravel()
v=wave+.5*b
print(json.dumps({'forward_tol':float(tau),'relative_adj_res':float(np.linalg.norm(AH(back)-b)/np.linalg.norm(b)),
                  'direct_reciprocal_difference_over_direct':float(np.linalg.norm(back-adjoint)/np.linalg.norm(adjoint)),
                  'sparse_preconditioner_dot_error':float(abs(np.vdot(u,M(v))-np.vdot(MH(u),v))/(np.linalg.norm(u)*np.linalg.norm(v))),
                  'gmax':float(np.max(np.abs(kh)))}))

# Same cloud with doubled contrast amplitude; original full-grid convolution remains fixed.
m=(.04+16*np.exp(-((x+.12)/.19)**2-((y+.05)/.24)**2)
       +12*np.exp(-((x-.14)/.15)**2-((y-.16)/.12)**2)).ravel()
circ=1/(1-m.mean()*fft.fft2(kernel(h*np.hypot(ii,jj))))
Lm=(L0+cell*k*k*sparse.diags(m,format='csc')).tocsc()
t0=time.perf_counter(); fac=splu(Lm)
print('high five-point factor',time.perf_counter()-t0,fac.L.nnz+fac.U.nnz)
solve('high identity forward',A,m*wave,lambda v:v)
solve('high constant mean periodic forward',A,m*wave,P)
solve('high five-point forward',A,m*wave,M)
d41=d1-(h*h/12)*(d1@d1)
d4=sparse.kron(d41,eye,format='csc')+sparse.kron(eye,d41,format='csc')
L0=d4+(k+1j/L)**2*I+1j*k/h*sparse.diags(faces.ravel(),format='csc')
Lm=(L0+cell*k*k*sparse.diags(m,format='csc')).tocsc()
t0=time.perf_counter(); fac=splu(Lm)
print('high fourth-order factor',time.perf_counter()-t0,fac.L.nnz+fac.U.nnz)
solve('high fourth-order forward',A,m*wave,M)
solve('high fourth-order adjoint',AH,b,MH)
```
