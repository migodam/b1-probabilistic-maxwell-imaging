# 方程、基线与计费合同

## 正演和数据

二维标量 TM 使用 \(E=B+GJ,\ J=XE,\ Y=SJ\)。\(G,S\) 复用父研究圆盘积分 TM Green 核和准确圆盘自项，入射使用父程序复相位，独立造数为 96² 方脉冲 Galerkin 及其高阶自项。3.2λ 方域，实材料盒 [0,6]，同位置全环 16 发×32 收，右半环 8 发×16 收，额外 8 发×16 收合成探针。在线只用 \(Y,B,G,S\) 及冻结实盒。真材料、干净端口、留出复场进入离线评分与预先指定的真材料诊断。低噪声、变对比度观测根据冻结源重新构造，详见冻结设计。[父研究方法](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/methods.html)

对 \(S\) 的可靠右奇异向量 \(V\) 采用 10% 相对截断，\(J^d=V\Lambda_r^{-1}U_r^*Y\)，\(P=I-VV^*\)。\(J=J^d+Nz\) 且 \(N\) 是 \(P\) 的正交基。实际 FFT-TSOM 合成使用原 \(\mathrm{span}(PF_m)\)，保留非等距系数的 PR+ 规则。机制比较用同一张成空间的 QR。原生阶段角数 5、8、10，分别有 100、256、400 个 Fourier 列（有效秩在结果表有列）。\(L_-\) 是 Neumann 图 Laplacian 限制到暗空间。任意秩扫参另用同有效秩的嵌套 Fourier。工作区对照继承原 2D CIE 链和错题本，采用固定终点 50、125、200，保存系数开方门的实际轨迹。[FFT-TSOM 原作者书目](https://www.ece.nus.edu.sg/stfpage/elechenx/Publications.htm) · [原作者 CIE](https://mdpi-res.com/bookfiles/book/2283/Microwave_Imaging_and_Electromagnetic_Inverse_Scattering_Problems.pdf) · [作者后续 FFT-TSOM 公式](https://renchengsong.github.io/papers/TGRS2329032.pdf)

## 两种消元和源校正

暗状态将 \(A=I-XG\) 和 \(XB-AJ^d\) 投影到暗空间，解 \(N^*ANz=N^*(XB-AJ^d)\)。沿粗/细分解，设矩阵四块 \(A_{cc},A_{cf},A_{fc},A_{ff}\)，由细块诱导 \(\Sigma=A_{cf}A_{ff}^{-1}A_{fc}\)、\(c=A_{cf}A_{ff}^{-1}b_f\)。精确粗解 \((A_{cc}-\Sigma)z_c=b_c-c\)，再做细回代。直接删块满足 \(A_{cc}(z_c^{\rm trunc}-z_c)=c-\Sigma z_c\)。净源项、反馈矩阵和两块条件互有作用。

实际逐源完整残差 CIE 求 \(\min_z\|W_\beta[(I-XG)(J^d+Nz)-XB]\|^2w_D+\|S(J^d+Nz)-Y\|^2w_S\)。原生使用 \(W_\beta=\beta/(1+\beta\chi)\)，\(w_{D,s}=\|B_s\|^{-2}\)、\(w_{S,s}=\|Y_s\|^{-2}\)。因此相对备忘录用 \(R=\chi/(1+\beta\chi)\) 写出的定义，状态多乘 β 并在整个比较中保留。β=0 的 CSI 合同用原状 \(W=I\)，Phase 0 分开复现。各源有自己的数据与状态权重比分量。

令对应逐源堆叠设计为 \(D=[D_c,D_f]\)。消元是 \(\|(I-D_fD_f^\dagger)(D_cz_c-b)\|\) 的 QR/变量投影。实际实现通过公共状态 QR 和逐源接收低秩修正，避免用平方条件数的正规方程作精确参考。与暗状态 Schur 的差别可追到亮状态行、接收残差及 CIE 的重新加权。正常矩阵 \(H=D^*D\) 用于说明 \(\Sigma=H_{cf}H_{ff}^{-1}H_{fc}\)、\(c=H_{cf}H_{ff}^{-1}h_f\)，离线估计条件以及定义消融。反馈谱范数多数行用确定性幂迭代，代表源 0 个别行以极值谱复算。完整 LS 的常规逆条件指标为 \(\sqrt{\mathrm{rcond}_1(H)}\)，一些关键分块带源 0 奇异值。[逐源合同和实现](phase1/linear.py)

## 方法对照

|方法|采用的电流更新|
|---|---|
|A0|完整暗状态或完整 LS 高精度解。在线完整 LS 用等价受约束物理 LU 和小接收 Schur 方程。|
|A1|只在同一粗空间重新优化并令细坐标为零。|
|A2|直接投影全解。仅用于表达误差分解。|
|A3|精确消元与精确回代。外层同一读出时应复得 A0。|
|A4|分别移除反馈矩阵或有效源，保持另一项与精确细回代。|
|A5|粗两步、细两步、再粗两步、再细两步，同一原始残差反馈。第二轮粗步骤包含细解带来的源和反馈。|
|CGLS8|全暗空间连续 8 个 CGLS 步；与 A5 共享原算子及逐列权重，计算 `D` 和 `D*` 各 8 次。|
|Native|现有 CIE–FFT-TSOM Hard 按原非正交坐标做逐源 PR+ 与精确一维线步，读取同一材料回归。|

在线材料读出是在 \(r=\beta\chi/(1+\beta\chi)\) 的同盒变换内对 \(r(E+\beta J)\) 作各像素加权实最小二乘，变换回到 χ。空气初值和同一个 \(J^d\)，每个外步继承上一步电流。真实切线独立使用 \(S(I-XG)^{-1}HE\)，亮电流随材料变化。固定 Y reduced objective 用包络定理核对梯度，误差最大相对 1.14×10⁻⁸、绝对 1.45×10⁻¹¹。[独立切线合同](phase1c/FROZEN_PROTOCOL_ZH.md)

计费包含实际每臂可复用谱因子、正交化、原始残差及内层算法和已完成的原频材料候选审计。共同物理模型读取和离线留出评分从在线成本移出。表内显式分列逐外步 D、D*、额外 G 调用及稠密 LU/RHS。墙钟有并发负载影响，CPU 前缀也保留。阶段结束前已按物理拟合复核的最低训练误差材料才进入共同前缀输出。同期只设计六个材料簇，区间用于解释大小与方向。
