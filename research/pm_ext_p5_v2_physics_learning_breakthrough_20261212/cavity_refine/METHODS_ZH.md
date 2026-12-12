# 用守恒细节补偿闭腔的跨网偏差

[研究裁决](REPORT_ZH.md) · [实际冻结](FREEZE_ZH.md) · [独立开发](DEV_CONTRACT_ZH.md) · [数字参数](LOCK.json) · [观测 ID](inputs.csv)

## 1　物理观测

采用 Inv_SLAM 高 Q 组的 [PEC 模态 Galerkin VIE](../../port_maxwell_highq_parasitic_20261209/geometry.py)，沿用 [P5 的互易材料切线与复波口径](../../pm_ext_p5_physics_learning_20261212/cavity/METHODS_ZH.md)。六件独立介质来自寄生口母研究的 pmpc09_3d_01 至 06。十二个有限探针模式位于六面导体腔，材料立方域边长为主频波长的 .24。拟合频率 3.00 GHz，四个活动口为零基索引 1、4、7、8，20 个开关码。输入用原始带噪复矩阵每码 10 个互易上三角，合计 200 个复数，经实虚拆分得到 400 个实数。硬件合同为 75 dB、导通 2 Ω、单程 1 dB。观测生成有器件公差，重建只知道标称器件。测试不额外读取空场测量。用母合同解析空场阻抗校验平台误差。

取 exp(−iωt)，归一频率 f=当前频率/3 GHz，κ=−2πif。把每格对比度在三个方向重复成对角矩阵 X，空腔端口源 B₀，模态 Green 矩阵 G=Gᵀ，变压器功率比例 a。归一化到 50 Ω，

    E = B₀ + G κ X E
    Z = Z₀ − a ΔV B₀ᵀ κ X E
    dZ = −a ΔV κ Eᵀ dX E
    P = (I+Z)⁻¹ ,    S = I−2P ,    dS = 2P dZ P

令 j=κXE，得到 (I−κXG)dj=κ dX E 和 B₀ᵀ(I−κXG)⁻¹=Eᵀ。代入 dZ=−aΔV B₀ᵀdj 即得材料切线。每个拟合状态解 12 个开路驱动。被动口索引 p、活动口 A，第 k 个开关反射矩阵 Γₖ 下的入射响应 L 满足

    L_A = I
    L_p = (I−Γₖ S_pp)⁻¹ Γₖ S_pA
    Fₖ = S_AA + S_Ap L_p
    dFₖ = Lᵀ dS L

对 L_p 方程微分得 dL_p=(I−Γₖ S_pp)⁻¹ Γₖ(dS_pA+dS_pp L_p)。由 S 与 Γₖ 对称及 (I−ΓₖS_pp)⁻¹Γₖ=Γₖ(I−S_ppΓₖ)⁻¹ 可知 S_Ap(I−ΓₖS_pp)⁻¹Γₖ=L_pᵀ。代入波式即可合为 LᵀdSL。普通转置来自互易，损失导数用 Re(Jᴴr) 对应实虚堆叠的 Jᵀr。

[common.py](common.py) 只压缩对比度严格非零的电流分量。若投影外 X=0，则 j 的相应行严格为零，压缩系统恰是原系统在这些行消元后的结果。复单精度 LU 后用复双精度重建全部场，按原矩阵的支撑残差逐次解校正量。各非零单元相对源的合并 Frobenius 残差要求 ≤1e−7，散射最大奇异值要求 ≤1+1e−8。完整场仍用于所有单元的导数，包括零材料单元。

[独立随机支撑核验](profile.json) 在 12³、366 个非零单元时对比母双精度实现，裸阵波和全材料雅可比相对差分别为 4.53×10⁻¹⁵ 和 1.28×10⁻¹³。366、622 和 944 个非零单元时，各耗时 .42、1.02 和 1.91 秒。守恒子问题的[独立已知解核验](dual.json)含双侧活动约束，216 个守恒块，最大解偏差 2.67×10⁻¹⁵。

## 2　共同均值与直接对照

设 m∈[0,4]²¹⁶ 为粗格均值，U 把每个均值复制到对应 8 个细单元。UᵀU=8I，体平均算子 M=Uᵀ/8，子格零均值投影 Π=I−UM。每个细格材料 u 唯一分解成 Um+q，其中 m=Mu，Πq=q。

先按原合同在 6³ 拟合，随后将 Um 送入 12³ 全波模型。J 表示当前细格原波实雅可比，r 表示实残差，粗参数切线 A=JU。响应和雅可比在每个网格都用相同噪声尺度标准化。6³ 用每个实分量的热噪声与母开发件估计的离散误差平方和开根，12³ 只用热噪声。R 纵向拼接 I/.75 与相邻面差分 D/.55。

若均值拟合完全忽略子格起伏，估计器会把本可由 Jq 解释的波部分分配给 m。为在候选方向上区分两者，把边缘化作为待证伪的局部近似。固定当前 m，令每块 dᵢ²=β mᵢ(4−mᵢ)/8。因为 0≤u≤4 推出 u²≤4u，块内方差至多为 4mᵢ−mᵢ²。除以 8 是第二组开发前固定的建模缩放。令 Δ 为每块带 dᵢ 的对角矩阵，Q=JΠΔ，每步暂引入一个局部变量 z。

    min_{v,z} ½ ‖r+A(v−m)+Qz‖² + ½ ‖z‖²
              + ½ ‖Rv‖² + μ/2 ‖v−m‖²
    0≤v≤4 ,    |vᵢ−mᵢ|≤.8

对固定 v，记 b=r+A(v−m)。最优 z 满足 (I+QᵀQ)z=−Qᵀb。代回前两项得到 ½ bᵀ[I−Q(I+QᵀQ)⁻¹Qᵀ]b。用 I+QQᵀ 左乘方括号，逐项抵消后恰为 I。故只需在 400 维观测空间解 W=(I+QQᵀ)⁻¹，均值二次系统的 Hessian 为 AᵀWA+RᵀR+μI。z 在这一步消去，不能直接当成材料，也不进入读出。候选仍须在真实 12³ 方程上复算，要求未经 W 修改的原波平方残差及加 R 后的目标均下降。

C、D、B 使用开发所选 β=1，各自从头求 m，在相同出发点比较细节。C0 使用 β=0，于是 W=I。该直接法避免因边缘化主动折减某些数据方向而给 B 过于有利的比较。C0 与 C 都将自身的常量块材料送入 12³ 读出。

## 3　同均值、不同细节

定义可行集 K(m)={u∈[0,4]¹⁷²⁸, Mu=m}。C 取 Um。D 将 m 作普通三线性插值，边界最近值延拓。B 以 12³ 常量块起点处的均值数据曲率 diag(AᵀA) 构造权重，使用 [P5-v2 的同一个 3745 参数连续场](../implicit.py) 拟合 m。输入为归一坐标和四尺度正余弦，宽 48 两层 SiLU，固定种子 5121264，64 次 Adam，未读取配对训练数据、旧权重或其他对象。与前轮共用拟合算法，改在 12³ 体素中心调用连续场 sample，跳过仅作用于离散 m 的质量与保边混合。给 D 和 B 的插值各做完全相同的正交投影 P_K，得到引导 h。后续固定 h。

令 u₀=Um。每次在当前 uₜ 重新求解原全波与互易切线，解

    min_{u∈K(m)}   ½‖r+J(u−uₜ)‖² + λ/2 ‖u−h‖² + μ/2 ‖u−uₜ‖²

这里真正保留 216 个固定均值，子问题另外允许至多 1512 个零均值自由度。两条细节臂的表示能力和正则系数相同。不能把这两臂描述成只有 216 个可动体素参数。D 和 B 的唯一区别是 h 的来源。

### 投影与对偶的推导

每块对 z 投影时，KKT 等式给出 uⱼ=clip(zⱼ−c,0,4)。唯一投影满足 Σⱼuⱼ=8mᵢ。左侧是 c 的连续非增函数，在 min(z)−4 与 max(z) 处分别取 32 与 0。二分后按当前自由集修正平均误差。若有平台段，乘子 c 可以不唯一，严格凸的投影目标仍保证 u 唯一。自由集 F 上 c 的微分为 Σⱼ∈F dzⱼ/|F|。该块的投影导数在 F 上减去自由集均值，活动分量为零。若无自由项取零。记这个对称幂等矩阵为 T。

令 τ=λ+μ、a=(λh+μuₜ)/τ、b=r−Juₜ。将两个二次罚合并为 τ‖u−a‖²/2 加常数，数据项写成 maxₚ [pᵀ(b+Ju)−‖p‖²/2]。有限维凸问题的最优条件为

    p = b + Ju
    z = a−Jᵀp/τ
    u = P_K(z)

令 ψ(z)=max_{v∈K}[zᵀv−‖v‖²/2]。唯一最大点是 P_K(z)。分别用 z 和 z+δ 的最大点给出上下界，即有 P_K(z)ᵀδ ≤ ψ(z+δ)−ψ(z) ≤ P_K(z+δ)ᵀδ。投影 1-Lipschitz，余项不超过 ‖δ‖²，故 ∇ψ=P_K。对偶最小化目标、梯度及分片 Hessian 为

    φ(p) = ½ ‖p‖² − pᵀb + τ ψ(a−Jᵀp/τ)
    ∇φ(p) = p−b−J P_K(a−Jᵀp/τ)
    H(p) = I + J T Jᵀ/τ

T 是半正定投影，故 H 至少为 I。采用 400 维半光滑 Newton 加回溯。只排除均值严格等于 0 或 4 的固定块。记录投影驻点误差 ‖u−P_K(u−∇q(u)/τ)‖∞ 和均值误差。完整实现见 [detail.py](detail.py) 与 [reconstruct.py](reconstruct.py)。这个推导只给出当前凸子问题的唯一解，不能保证非线性全局最优或未见波改善。

## 4　什么算作真正的收益

同均值下令 q=u−Um，真实材料 t 的均值与细节为 Mt、Πt。由 Uᵀq=0，

    ‖u−t‖² = 8‖m−Mt‖² + ‖q−Πt‖²

所以 B 相比 C 的材料平方误差之差等于 ‖q_B‖²−2 q_BᵀΠt，改善需要与真实块内结构有足够正重叠。同理对带噪测量 y，记真实无噪波 y₀，两个预测 p、p+δ，按每组额定复热噪声 σ 归一，以实部内积和每复样本均值计，

    RMS²(p+δ−y) − RMS²(p−y)
        = RMS²(δ) + 2Re⟨δ,p−y₀⟩ + 2Re⟨δ,y₀−y⟩

因此原波拟合更好也不足以推断留出波改善。逐件保存三项的符号与闭合误差。6³ 评分使用 m，12³ 使用实际参与原波预测的 u。固定阈值 .35，内部是参考值达到阈值的体素，背景 RMS 是其余体素的预测对比度 RMS。H1 为 14 口系统新增两接收口相对四驱动的 8 个复数，H2 为 3.36 GHz 八个新码的 80 个上三角复数，沿用母留出设计的 3.5 Ω 和 0 dB 端接。均按 σ=.0002 计。单端点热噪声参考沿用每组 χ² 分布 .995 分位点。六件既有对象与八个开发介质严格区分，不作总体推断。

## 5　独立开发、封存与复算

### 八件开发介质

[第一组](development_inputs.csv)使用种子 806052 至 806055，[第二组](development2.csv)使用 845052 至 845055。材料为独立三维随机频率、方向与相位合成的水平集，36³ 采样后体平均至 12³。两组均另抽开关码、器件误差与热噪声。第一组器件因子服从均值 1、标准差 .01 的正态分布，第二组用母合同的 [.995,1.005] 均匀分布。两组均只挂载物理合同，未挂载原六件的测量和标签。独立生成程序允许读取各自造波标签并选择两个离散候选参数。其形状生成器不进入任何在线反演。

[第一组结果](development.csv)中 λ=8 与 64 各有 2/4 件同时改善双波，各 4/4 件细格 IoU 不降。三项相对损失的几何平均 .97106 和 .97496，选 8。[第二组](development2.csv)的 β=0 和 1 均各 4/4 件同时改善双波与细格 IoU。主格中位误差 .3087、.2904，三项绝对损失几何平均 1.1990、1.1235，故四臂的 C、D、B 均预选 β=1，C0 始终是预留 β=0 的强对照。[选择器](select_policy.py)在正式组加载前写入 [LOCK.json](LOCK.json)。追加组由[另行冻结](direct/FREEZE_ZH.md)的直接均值法解释差异，三个分支都用 β=0，未重选任何超参数。

### 实际数据隔离

两次正式重放分别使用只含源代码、contract.json 与 legal.npz 的独立 CPU 环境。H1、H2 的预测物理模型由装置几何计算。先保存 materials.npz 和 materials.json，再保存裸波 bare.npz 和 bare.json。主机仅在裸波封存后从原始 sealed.npz 取出 h2_code，存为 nominal.npz，只有这个 8×8 名义码表发回求解环境。已知负载按 1.12 归一频率重新计算，再保存 predictions.npz 与 seal.json。若在单机复现，[名义码装配器](assemble.py)在找不到 nominal.npz 时会取相同的 h2_code 键。该阶段不取任何评分键。所有预测封存后在另一台机器读未见波和材料标签计分。后续增广重算只取封存预测和物理模型，不改变端点。

四臂材料和读出数组的前两轴按 01 至 06 及 C、D、B、C0 排列。追加组按 C0、D、B 排列。每件每臂另有 NPZ，记录 x、u、上一级估计 x0、引导、拟合波、试探材料及 trace_json。后者是逐次原波审核、二次求解、费用、引导记录。guidance.csv 的 displacement 和 blend_mean 来自共享网络粗格近端返回值的内部诊断。实际引导取神经场在细格的采样投影，guide_rms 是该引导相对块常量的 RMS。网络先将均值除以 max(max m,.05)。权重为曲率除以其均值后开根，截在 [.25,4]，再乘 1+2 倍归一材料并归一求和。具体网络和 Adam 日程见[共享先验推导](../cavity/METHODS_ZH.md)及[源码](../implicit.py)。

### 运行

从项目根目录执行。输入沿用[手册登记](../../experiment_handbook/COHORTS.csv)的 [高 Q 组](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) closed_modal 的 contract.json、legal.npz 和 sealed.npz。脚本依赖当前目录、上级的 implicit.py、cavity/engine.py、历史评分表 cavity/scores.csv 和母算子目录 port_maxwell_highq_parasitic_20261209、port_maxwell_parasitic_ceiling_break_20261209、port_maxwell_vector_20261206。运行环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cpu、threadpoolctl。出图另需 Matplotlib 和 DejaVu Sans。这里复制代码到同级新目录，避免覆盖发布表格。时间与浮点末位依机器而变。

~~~sh
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
R="$U/cavity_refine_replay"
test ! -e "$R"
cp -R "$U/cavity_refine" "$R"
Q="$R/direct"
export P5_CAVITY_INPUT=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
export P5R_OUT=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_refine_replay
export P5_DIRECT_OUT="$P5R_OUT/direct"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python "$R/select_policy.py"
python "$R/empty_check.py"
python "$R/formal.py"
python "$R/assemble.py"
python "$R/score.py"
python "$R/verify.py"
python "$R/check_precision.py"
python "$R/tables.py"
python "$R/plot.py"

python "$Q/direct.py" fit
python "$Q/direct.py" assemble
python "$Q/score_direct.py"
python "$Q/direct.py" verify
python "$Q/direct.py" precision
python "$Q/graphics.py"
python "$Q/audit_pair.py"
~~~

上面的选择器只核验已归档开发表和冻结配置，不覆盖配置。若希望重做独立开发，在另一个同级副本中运行下列脚本。开发重算用于核对两组选项的排序，保留正式重放使用的原锁定文件。

~~~sh
python "$R/profile.py"
python "$R/develop_inputs.py"
python "$R/develop.py"
python "$R/develop2.py"
~~~

若已有数值包，将 P5R_OUT 与 P5_DIRECT_OUT 分别指向四臂与追加的档案目录，省去 formal、fit、assemble、precision 与 check_precision 阶段，即可重复评分、核验、生成表图。两轮的 [时钟](summary.json) 与 [追加时钟](direct/summary.json) 均逐件全额计算装配。主机导入、网络传输、保存归档、离线评分和增广重算不纳入 210 秒。最早达到限制的判定以完整原波和正则目标复核后的时间为准。没有用尚未完成的候选或后验标签选点。

### 独立数值复核

[双精度核验](check_precision.py)用母模型增广方程重算 H1，把四个驱动口及两个接收口视作活动子系统，其余八口端接归一阻抗 1。比较六口散射矩阵的末两行前四列。H2 重新做双精度开路体解并装配八码，另对首码直接增广，使用 Zₗ=(1+Γₗ)/(1−Γₗ)。[离线脚本](verify.py)还逆序消元重算 H2，逐项复核原波、受理条件、两格材料与时间。对两个端点，独立重解导致分数差的变化绝对值由两个预测向量改变量的 RMS 之和控制，因为 |‖a‖−‖b‖|≤‖a−b‖。使用相同的物理离散和端口定义，这项检查无法排除共同的建模偏差。

原生 6³ 和 12³ 标签分别取自母材料参考数组。对细格分解使用 12³ 标签的块均值。计算零均值 q 与真值的交叉项时，从真值中减去任何块常量都不改变结果，因为 qᵀU=0。因此 details.csv 的真值交叉与 [split.csv](split.csv) 的能量恒等式一致。涉及不同均值 C0 的首组比较，直接使用两个完整材料的平方范数差和交叉项，不强行作同均值解释。

[本组提交文件清单](PACKAGE_FILES.csv)按项目根目录列出本组代码、文档、图表和数值档案。共享依赖与母轮观测见[外部输入清单](EXTERNAL_INPUTS.csv)。
