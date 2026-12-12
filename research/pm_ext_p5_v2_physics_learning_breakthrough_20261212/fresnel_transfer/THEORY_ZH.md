# 在体积分数坐标网络中引入相干的复波误差

[第八轮预注册](FREEZE_ZH.md) · [在线物理连接](transfer.py) · [实导数与等迹损失](coherent.py) · [独立数值核验](transfer_check.json) · [实测裁决](REPORT_ZH.md)

本轮要区分两个问题。相同格点幅度的两团误差，可能因收发场相位不同而在测量中相消或叠加。网络是否能在内层拟合中利用这种区别，可以用真实导数直接检验。它是否能在原波受理后改善带外交叉极化，则需要独立实测，不能由前一项逻辑推出。

## 1　四种算法在哪一步不同

记 \(x=\varepsilon_r-1\) 为最近受理的 24³ 实对比度，\(W\) 为其当前 LM 工作集，最多 1,152 格。原拟合的 13 频同极化复数观测记为 \(b\)，按现有仪器加权的正向波为 \(F\)。把 \(x\) 的物理 LM 步裁剪到 \([0,7]\) 得 \(z\)，本步尚未稀疏化。记可修改支撑 \(S=\{j:z_j>0\}\subset W\)，\(R_S\) 抽取 S 中各格，\(R_S^T\) 放回原网格并在其他位置补零。

- C 走原生物理，无神经场。
- N 完整复用[第六轮体积分数 B](../fresnel_trajectory/trajectory.py)。B 在 N 的坐标拟合中只增加下文一项损失，两者同一网络、同一种子、同一 64 次更新和同一后续物理筛选。
- D 只用同一积分核下的局部常数拟合。它可检验是否需要神经表示。分离新增波损失作用的直接对照是 B 对 N。

每次提议单独从种子 5121264 的 3,745 参数坐标 MLP 初值开始。两层宽 48 的隐藏层使用 SiLU，输入是格心的 Fourier 特征。未使用历史权重或目标几何。每臂分别从空气开始，故第一条提议之后 B、N 可能沿不同物理轨迹推进。相同受理序号不意味着当前 \(x\) 完全相同。

## 2　由离散 Maxwell 方程得到真实 PP 行

在一个频率上记 \(X=\operatorname{diag}(x)\otimes I_3\)，\(\mathcal G\) 为含自项和物理系数的离散互易 Green 矩阵，满足 \(\mathcal G^T=\mathcal G\)。可逆工作点处，对于发射模式的入射场 \(t_s\)，接收虚源场 \(r_m\)，定义

\[
 E_s=(I-\mathcal G X)^{-1}t_s,\qquad
 E_m=(I-\mathcal G X)^{-1}r_m,\qquad
 a_{ms}=\rho\,r_m^T X E_s .
\]

\(\rho\) 含体素体积及接收尺度，沿用[球面接收端口约定](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)。这里 \(T\) 是普通转置。令 \(D=\operatorname{diag}(d)\otimes I_3\) 为实材料方向。对 \((I-\mathcal G X)E_s=t_s\) 求导，

\[
 (I-\mathcal G X)\dot E_s=\mathcal G D E_s,\quad
 \dot E_s=(I-\mathcal G X)^{-1}\mathcal G D E_s.
\]

代回离散端口，得

\[
 \begin{aligned}
 \dot a_{ms}
 &=\rho\,r_m^T(D E_s+X\dot E_s)\\
 &=\rho\,r_m^T[I+X(I-\mathcal G X)^{-1}\mathcal G]D E_s\\
 &=\rho\,r_m^T(I-X\mathcal G)^{-1}D E_s\\
 &=\rho\,E_m^T D E_s
  =\sum_{j\in W}\rho\sum_{\alpha=1}^3 E_{m,j\alpha}E_{s,j\alpha} d_j .
 \end{aligned}
\]

第三行由 \( (I-X\mathcal G)X=X(I-\mathcal G X)\) 左乘检查，第四行用互易性及 \(X^T=X\)。收发场都是当前 \(x\) 的总场，复用原 LM 方向中已经做过原式审核的场。没有为内层 64 次 Adam 再做体积求解。它是本离散模型在 x 的全波导数，精度受原方程场误差影响。

令频率 f 的标定增益为 \(g_f\)，相应权重为 \(w_f^{\rm inst}\)，拟合分母 \(P=\|w^{\rm inst}\odot b\|_2\)。依既有标定，\(\mathcal C_f\) 可以是恒等或复共轭。实材料变化下，原始合法 PP 行 i 的导数为

\[
 J_{ij}=\frac{w_f^{\rm inst}g_f}{P}\,
 \mathcal C_f\!\left(\rho_f\sum_{\alpha=1}^3
 E_{m,j\alpha} E_{s,j\alpha}\right).
\]

若 \(\mathcal C_f\) 为共轭，以上为实线性导数，这是 \(d_j\in\mathbb R\) 的直接结果。实变量的伴随由
\(\Re\langle Jd,r\rangle=d^T\Re(J^H r)\)
确定，\(H\) 为共轭转置。对 \(g\overline{a}\) 的拉回为 \(g\overline r\)，因为
\(\Re\{\overline{g\overline a}\,r\}=\Re\{\overline a\,g\overline r\}\)。对 \(ga\) 则为 \(\overline g r\)。仪器权重和 P 同样随拉回保留。源、接收索引严格使用当前有效 PP 键。缺失、饱和、其他极化和留出频率均无额外行。

## 3　如何在 CPU 上保留全部相干项

只对 S 上的列，逐频堆叠实部与虚部

\[
 A_f=\begin{bmatrix}\Re J_{f,S}\\ \Im J_{f,S}\end{bmatrix},\quad
 G=\sum_f A_f^TA_f=\Re(J_S^H J_S),\quad
 \tau=\operatorname{tr}G=\sum_f\|J_{f,S}\|_F^2 .
\]

实对称矩阵 G 半正定。对任意实误差 \(e_S\)，直接展开

\[
 e_S^TGe_S=\sum_i\left|\sum_{j\in S}J_{ij}e_j\right|^2
 =\sum_jG_{jj}e_j^2+2\sum_{j<k}G_{jk}e_je_k .
\]

最后一项可正可负，取决于每一复测量行内的体素干涉。不同测量键先各自形成能量再求和。将 G 换成对角阵会丢掉这种相位信息。举例，单行 \(J=(1,1)\) 时，\((1,1)^T\) 和 \((1,-1)^T\) 的格点误差平方和均为 2，波能量分别是 4 和 0。

[实现](coherent.py)按原始几何行每次 128 条形成导数，逐频将实虚堆叠传给双精度对称秩 k 更新，累计上三角后镜像。无低秩、随机或频率抽样。若有 m 个有效 PP 复数、\(s=|S|\)，累计乘法量级为 \(O(ms^2)\)，单频临时存储量级为 \(O(m_f s+s^2)\)。每次拟合重新组装，64 次网络梯度共享同一 G。主机与模型的实际费用均在 210 秒内。

每次对全局零基格号 \(j\) 固定
\(d_j=\sin((j+1)\sqrt2)+\cos((j+1)\sqrt3)\) 于 S，其余置零。用[原母算子](../fresnel/pair.py)的 `jv` 和 `jh` 独立计算复向量、拉回以及仪器共轭。逐频比较 \(A_fd_S\) 与原复数作用的实虚堆叠，合频比较 \(Gd_S\) 与原拉回，并比较对角迹与全部行平方和，分母下限 \(10^{-30}\)。任何相对差超过 \(10^{-9}\) 触发数值失败记录。一个向量只能发现部分实现错误，不能给出任意方向的算子范数误差上界。第 7 节另在小问题上逐列检查。

## 4　等迹度量和解析梯度

原生成器按
\(M=\sum z,\ \widehat a=\min(7,(\|z\|^2+\|\nabla_h z\|^2/4)/M)\)
估计实体幅度，差分只算网格内每条边一次。空支撑返回零。对非空候选取

\[
 u=\operatorname{clip}(z/\widehat a,0,1),\quad
 w_j=\frac{1+2u_j}{\sum_i(1+2u_i)},\quad D_w=\operatorname{diag}w .
\]

\(h_\theta\) 是网络输出的连续场结点。\(K\) 使用三轴可分的 \((1,6,1)/8\) 和零延拓，完整推导见[第六轮公式](../fresnel_trajectory/THEORY_ZH.md)。一维帐篷函数在本格积分 3/4，在左右格各积分 1/8，故 K 是分片三线性结点插值的精确体平均，且 \(K^T=K\)。定义 \(e=Kh_\theta-u\)。N、B 的损失分别为

\[
 \mathcal L_N=e^TD_w e,\qquad
 \mathcal L_B=\mathcal L_N+e^T R_S^T(G/\tau)R_S e .
\]

\(\tau=0\) 或 S 为空时设第二项为零并登记。正常时 \(\operatorname{tr}D_w=1\)，又因 \(R_SR_S^T=I\)，有
\(\operatorname{tr}(R_S^T G R_S/\tau)=1\)。等迹针对**单元误差坐标**，既不保证两项数值相等，也不保证网络参数空间梯度范数、训练时长或每格权重相等。例如独立同方差零均值误差的协方差为 \(\sigma^2I\)，由 \(E(e^THe)=\operatorname{tr}(H E[ee^T])\) 可得两项期望都为 \(\sigma^2\)。结构误差一般不满足这个模型。若用材料误差 \(\widehat a e_S\) 写新增项，按 \(\widehat a^2\tau\) 归一化后与上式相同。原 z 若有格高于 \(\widehat a\)，则 \(\widehat a u\ne z\)，此时内层度量只能解释相对截断占据率目标的偏差。

固定本次物理候选与 J，记 \(H=D_w+R_S^T G R_S/\tau\)。因 \(H^T=H\)，有

\[
 d\mathcal L=(de)^THe+e^TH\,de=2(He)^T K\,dh_\theta,\quad
 \nabla_\theta\mathcal L=
 \left(\frac{\partial h_\theta}{\partial\theta}\right)^T 2K^THe .
\]

先显式计算结点梯度，再用自动微分拉回网络参数。局部项与 N 沿用单精度，复导数、G 及新增结点梯度先双精度形成，末端转回网络精度。两个网络都只拟合 64 步，前 40 步学习率 0.009，后 24 步 0.003，动量 0.9 和 0.99，数值稳定项 \(10^{-8}\)。不跨物理步传递网络权重。D 令 \(h_i=[K^T(w\odot u)]_i/[K^Tw]_i\)，来自局部常数的带权平方误差闭式解。

## 5　为什么新损失不承诺复波更准

三个先验都在 S 内把 \(Kh\) 按欧氏距离投影到 \([0,1]\) 和 \(\sum f=M/\widehat a\) 的交集，再令 \(v=\widehat a f\)。这一步保证材料对比度总量，投影使用格点欧氏距离，波损失可能随之变化。再取 \(d=v-z\) 并通过原切线过滤

\[
 (J_{\mathbb R,W}^T J_{\mathbb R,W}+\mu I)b=\mu R_W d .
\]

\(J_{\mathbb R,W}\) 是 W 上原 PP 导数的实虚堆叠。最多 8 步 CG，原相对残差目标为 0.05。第 \(j=0,1\) 次取
\(\alpha=2^{-j}\min(1,0.7\|z-x\|/\max(\|b\|,10^{-30}))\)，把 \(z+\alpha R_W^Tb\) 裁剪到盒内，保留不小于 0.02 的至多 768 格。第三次尝试按原算法回退纯物理。带内 13 频全波、拟合与正则目标、时钟全部合格才受理。若精确求上式，奇异值 \(\sigma\) 对应的分量缩放为 \(\mu/(\sigma^2+\mu)\)，越敏感的方向后续衰减越大。内层额外强调可见方向，后续又可能削弱对这些方向的校正。

即使不考虑投影和过滤，对最新受理材料 x 的线性化也不同于直接优化实测误差。设 \(r_z\) 是当前候选在实测 PP 上的残差。对材料偏移 d，线性化目标变化为

\[
 \|r_z+Jd\|^2-\|r_z\|^2
 =2\Re(r_z^HJd)+\|Jd\|^2 .
\]

训练项只反映一种波偏移平方，没有利用该交叉项决定方向。它也只在 x 的局部有效。确切地，令材料增量矩阵为 D，\(E_{X+D}\) 是扰动后总场，则

\[
 E_{X+D}-E_X=(I-\mathcal G(X+D))^{-1}\mathcal G D E_X .
\]

将其代入端口差并提取 x 处一次项后，余量为
\(\rho r_m^T(I-X\mathcal G)^{-1}D(I-\mathcal G(X+D))^{-1}\mathcal G D E_X\)。
它至少含两个 D 因子，但前后逆算子的范数可能很大，不能用一次项代替有限幅度原波审核。

即使同频 PP 已知精确，交叉极化或换频的导数也未必共享相同暗方向。取 \(J_{\rm PP}=(1,1)\)、\(J_{\rm TP}=(1,-1)\) 和 \(d=(1,-1)^T\)，则 PP 偏移为 0，TP 偏移为 2。该二格例子说明从 PP 二次型到 TP 的确定性上界需要附加算子条件。它不拟合实际实物。正式判断一律基于实测 TP。

## 6　同序号下如何比较复数变化

对两条已封存预测 \(a=\widehat b_N,\ c=\widehat b_B\) 和实测 \(y\)，记 \(\delta=c-a\)。B 的归一化平方误差改善量为

\[
 D=\frac{\|a-y\|^2-\|c-y\|^2}{\|y\|^2}
 =-\frac{2\Re\langle a-y,\delta\rangle+\|\delta\|^2}{\|y\|^2}.
\]

第一项的负值反映修正与原误差方向的关系，第二项始终消耗收益。也可将每条预测的平方误差写为
\(\||a|-|y|\|^2+2\sum_j(|a_j||y_j|-\Re(\overline{a_j}y_j))\)，分别量化模长和相位项。共同测量添上复数扰动 \(\eta\) 后，未归一化分差变为 \(D\|y\|^2+2\Re\langle\eta,\delta\rangle\)。当 \(\delta\ne0\)，取
\(\eta=-D\|y\|^2\delta/(2\|\delta\|^2)\)
达到平局，Cauchy 不等式说明最小相对范数是 \(|D|\|y\|/(2\|\delta\|)\)。[逐序号数据](network_waves.csv)保留有符号半径。预测相同则留空。该半径只表示排序敏感性，不能解释为仪器真实误差。

## 7　独立小规模核验

[check_transfer.py](check_transfer.py) 固定人工种子，构造 16 个位置的三分量复对称 Green 系统，两种仪器模式分别取恒等和共轭映射，选 13 个活动位置、共 50 条复数测量。由直接重解的中心差分检验全波导数，相对差 \(1.93\times10^{-11}\) 以内。逐列调用 Jv 后显式构造 Gram 作为独立参考，矩阵相对差 \(2.67\times10^{-16}\) 以内。直接计算的复波损失与二次型差 \(2.23\times10^{-16}\) 以内，结点梯度的中心差分绝对差 \(1.73\times10^{-11}\) 以内。非对角项的 Frobenius 范数约为总量 32.0%。[小问题原值](transfer_check.json)与[实测逐提议复核](metric.csv)分开记录，均不替代正式盲测。
