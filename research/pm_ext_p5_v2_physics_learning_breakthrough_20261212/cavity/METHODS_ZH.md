# 闭腔物理约束的神经场先验

[结论](REPORT_ZH.md) · [事前合同](FREEZE_ZH.md) · [18 个观测 ID](inputs.csv) · [全部端点](TABLES_ZH.md) · [共享先验](../implicit.py)

## 物理问题与隔离

沿用 [P5 闭腔物理合同](../../pm_ext_p5_physics_learning_20261212/cavity/METHODS_ZH.md)、[高 Q 闭腔母算子](../../port_maxwell_highq_parasitic_20261209/geometry.py)、V8 的端口复用与互易梯度（[本轮逐步推导](../THEORY_ZH.md)）。六件独立介质由 Inv_SLAM 寄生口研究生成，闭腔相同材料已在高 Q 组、强对照及 P5 报道。任何频率、方法、端口或噪声都不算新样本。本轮只重放原有测量，禁用测试标签、历史重建、目标模板、留出复波做训练、模型选择、阈值决定或早停。坐标网络所见仅为本次物理更新后的标量材料和局部曲率。无跨件参数传递。

六面 PEC，腔体尺寸为主频波长的 (0.80,0.72,0.64)，材料域为边长 0.24 的立方体。3.00 GHz、12 个探针模式、4 个活动端口、20 码、75 dB、2 Ω、单程 1 dB。主观测取 200 个互易复数。新站 H1 是 14 口系统的两个额外匹配接收口，保留 8 个源收复数。H2 在 3.36 GHz 使用 8 个新负载码，取 80 个上三角复数。H2 不能单独识别变频效应。造波用 12³ 细网，反演用 6³ 体素，边界与端口工作面沿用母合同，未模拟前端漂移。带噪拟合包含实际开关容差，在线只用标称负载。

## 可微物理链

按 exp(−iωt)，50 Ω 阻抗归一。f 为相对 3 GHz 频率，β=−2πif。材料对比度 x 在每单元三个分量重复成对角矩阵 X。空场单位端口激励 B₀，功率比例 a，单元体积 ΔV，公共空场阻抗修正 ΔZempty。一次开路体求解有 12 个右端。

    E = B₀ + G β X E
    Z = Z₀ − a ΔV B₀ᵀ β X E + ΔZempty
    dZ = −a ΔV β Eᵀ dX E

取电流 j=βXE，微分得 (I−βXG)dj=β dX E。利用离散互易 Gᵀ=G，B₀ᵀ(I−βXG)⁻¹=Eᵀ，代入端口工作即得 dZ。消去零材料单元的零电流后求解，雅可比仍用全部单元重建场。相对状态残差记录非零单元的开路体方程左、右两端之差的 Frobenius 范数除以右端范数。设 P=(Z+I)⁻¹，S=I−2P，则 dS=2P dZ P。第 k 个被动端接为对角 Γₖ。用 A 和 p 分别表示活动、被动端口。

    L_A = I
    L_p = (I − Γₖ S_pp)⁻¹ Γₖ S_pA
    Fₖ = S_AA + S_Ap L_p
    dFₖ = Lᵀ dS L

由微分可知 dL_p=(I−ΓₖS_pp)⁻¹Γₖ(dS_pA+dS_pp L_p)。因 S、Γₖ 对称，且 (I−ΓₖS_pp)⁻¹Γₖ=Γₖ(I−S_pp Γₖ)⁻¹，所以 S_Ap(I−ΓₖS_pp)⁻¹Γₖ=L_pᵀ。将 dL_p 代回 dFₖ 便得末式。此处全用普通转置。20 码不增加体域伴随求解。实值最小二乘把上三角残差实部和虚部拼成实向量 r，雅可比 J 亦然，梯度 Jᵀr 对应复表示的 Re(Jᴴr)。二者均除以每实部热噪声与母开发材料离散误差的平方和开根。

## 网络只控制边界代价

取 α=.75，τ=.55，R 由 I/α 与全部相邻差分 D/τ 纵向拼接。x 初值 .12。当前合法步集为所有满足 0≤x+d≤4、|dᵢ|≤.8 的 d。给正对角 W，定义

    q_W(d) = ½ ‖r+Jd‖² + ½ (x+d)ᵀRᵀWR(x+d) + μ ‖d‖² / 2
    H_W = JᵀJ + RᵀWR + μ I

每步先解 W=I 的严格凸盒二次步 d₀，记 z=x+d₀。C 直接审计 z。D 取 h=z。B 取连续场近端 h。D 和 B 将各面差分对应权重设为 wₑ=[1+(Dₑh/τ)²]⁻¹ᐟ²，幅度项保持 1，随后从同一 x、J、r、μ 重解整个二次问题。固定 h，wₑ 是光滑 TV 型面代价 √(1+v²) 在 v² 处的切线斜率的两倍。h 与最终候选不同，不能据此断言整条日程单调优化某个固定 TV 能量。每个候选都用真实原波重算，要求原波平方残差、本轮 W 下的非线性正则目标同时下降。边界候选拒绝后仍可审计 z。阻尼、停止及 KKT 阈值见[冻结表](FREEZE_ZH.md)。跨轮权重会变，原波严格下降不推出留出波下降。

### 为什么网络改动受物理可见性约束

记 d_W 为第二次严格凸子问题的唯一解，v=d_W−d₀。同一凸约束集的最优性给出

    vᵀ ∇q_I(d₀) ≥ 0
    vᵀ ∇q_W(d_W) ≤ 0
    ∇q_W(d_W) − ∇q_I(d₀) = H_W v − Rᵀ(I−W)Rz

第二个不等式减第一个，得

    ‖Jv‖² + ‖W¹ᐟ²Rv‖² + μ‖v‖² ≤ vᵀ Rᵀ(I−W)Rz
    ‖v‖_{H_W} ≤ ‖Rᵀ(I−W)Rz‖_{H_W⁻¹}

最后一步在 H_W 内积下用 Cauchy–Schwarz，v 为零时结论平凡。若两解位于同一活动面，活动坐标位移为零，自由坐标两梯度均为零，第一行取等号。该界在精确解下成立。对数值解，可将两次 KKT 投影误差无穷范数之和乘 ‖v‖₁ 加在第一行右侧。它说明高可见性方向会支付 ‖Jv‖² 代价，网络只能通过改变面权提供驱动力，无法修改数据项、校准或观测。对未见频率或站点没有同样的界。D 与 B 的差量才检验使用网络估计边界的增益。

### 如何区分网络作用和普通保边

再让 B、D 从完全相同的 x、r、J、μ 出发。记 T=D/τ 为缩放面差分，y_D=x+d_D，δ=d_B−d_D。重复上述相减，用 W_D 代 I，得

    (μ+α⁻²) ‖δ‖² ≤ δᵀ Tᵀ diag(w_D−w_B) T y_D
                     ≤ ‖δ‖ ‖T‖₂ ‖w_D−w_B‖∞ ‖T y_D‖

标量权重 w(t)=(1+t²)⁻¹ᐟ² 的导数为 −t(1+t²)⁻³ᐟ²，绝对值在 |t|=1/√2 处达到 2/(3√3)。据中值定理，

    ‖δ‖ ≤ 2 ‖T‖₂ ‖T(h−z)‖∞ ‖T y_D‖ / [3√3(μ+α⁻²)]

它给出同一起点、同一阻尼下神经场相对普通保边的单步影响上界。若网络只产生空间常量偏移，T(h−z)=0，两者二次步完全相同。多步迭代可能改变活动集、触发不同拒绝与回退，因此这条界不能直接套到两个最终重建上。

### 共享的连续三维场

体素中心归一到 [−.5,.5]³，输入包括 2r 与四组逐坐标正余弦。频率 q 依次为 .5、1、min(2,.33n)、min(4,.42n)，相位 2πqr，振幅为 1/√max(1,q)。27 维编码经过宽度 48 的 SiLU 层、带跳接的同宽 SiLU 层和标量线性读出。参数为 (27+1)×48+(48+1)×48+49=3745。每轮从相同种子 5121264 重置，Adam 64 步，前 40 步步长 .009，其余 .003，动量 .9 和 .99。只拟合 z 与物理曲率对角 a=diag(JᵀJ)，不复用上一次训练权重。

    s = max(maxᵢ zᵢ, .05)
    uᵢ = zᵢ / s
    pᵢ ∝ clip(√(aᵢ / max(mean(a),10⁻¹⁸)), .25, 4) (1+2uᵢ)
    min_θ Σᵢ pᵢ [fθ(rᵢ)−uᵢ]²

把 sfθ 截到盒内，按 z 与预测正值和的比率重标，比例限制到 [.5,2] 后再次截盒，记为 b。为保留强边界，定义

    eᵢ = Σ_{j 与 i 共面} (uᵢ−uⱼ)²
    mᵢ = .12+.48/[1+eᵢ/(6×.15²)]
    hᵢ = (1−mᵢ) zᵢ + mᵢ bᵢ

只有 fθ 是连续场。h 是指导面权的体素量。最终交付材料仍是全波审计通过的 6³ 体素。此处“近端”指物理更新中的学习修正，不主张此网络是某个凸函数的近端映射。对照图使用实际最终体素。解析场的独立梯度、连续采样和受限二次问题已知解检查见 [profile_inr.py](profile_inr.py) 与 [profile.json](profile.json)。

[Multi-Frequency Neural Born Iterative Method](https://ieeexplore.ieee.org/abstract/document/11153069) 以二维多频物理约束和多任务学习训练 Born 迭代网络。[ScoreField 预印本](https://arxiv.org/abs/2608.02937) 在对比度与电流的双场中引入预训练分数先验。本实现不需要预训练分数网络，材料候选必须通过原端口算子。[数据一致学习综述](https://arxiv.org/abs/2601.12831) 所述零空间方法与本地非线性可见性界适用条件不同。此处未证明非线性全局稳定性或扩散后验采样。

## 封存与独立计分

1. [engine.py](engine.py) 在线仅读母包 contract.json、legal.npz 的几何、名义负载、共同空场、噪声及同条件带噪读数。输出逐件全部试步、原波、网络候选、KKT、定时记录，最后写 materials.npz 与 materials.json。
2. [readout.py](readout.py) 另起进程，先把 18 份材料在 H1、H2 的裸阵矩阵写入 bare.npz，再从母包 sealed.npz 仅取名义设计 h2_code。该键与保护数组共存。装配 H2 后输出 predictions.npz 和 seal.json。模态馈电空场阻抗不依赖材料格，离线另查空场与端接重建偏差。
3. [evaluate_closed.py](evaluate_closed.py) 见证上述封存后才读取参考标签和留出测量，复用[母评分器](../../port_maxwell_parasitic_ceiling_break_20261209/evaluate.py)。主格为 6³，阈值 χ≥.35，背景为阈值外预测量的 RMS，内部为阈值内相对 L2。另将每体素重复 2³ 次对比原造波 12³ 材料。留出主分数为带噪波误差的 RMS 除以额定复噪声 σ=.0002。若误差仅为独立同分布圆对称高斯热噪声，则 2m 个实分量给出的单组门限为 √(χ²分布的 .995 分位数 / 2m)。两组按 Bonferroni 合计 99%，仅解释同一端点。另报相对带噪散射增量与无噪评分。
4. [verify.py](verify.py) 独立重算所有材料和波分数及当时决策。H2 用 Γ(I−S_pp Γ)⁻¹ 的另一消元顺序重放得到。[diagnose.py](diagnose.py) 在所有预测和评分锁定后才将 6³ 参考材料送入 H1/H2，令 c=F₆(x₆)−F₁₂(x₁₂)，d=F₆(x̂)−F₆(x₆)。无噪平方误差为 ‖c‖²+‖d‖²+2Re(cᴴd)，方向余弦分母为 ‖c‖‖d‖。c 是忠实粗格的偏差，其他估计可通过抵消取得更低波误差。另对第一件 C 的首个 H2 码，将被动口电流作为额外未知量独立求解，交叉核查波、完整雅可比及有限差分方向导数。全部额外费用单列。

## 复现

从项目根目录运行。所需软件为 Python、NumPy、SciPy、PyTorch、threadpoolctl 和 Matplotlib。数值环境按 [summary.json](summary.json) 记录。使用与[母轮强对照包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vvna-strong-controls-20261210)相同的 closed_modal 输入。默认位置为 .artifacts/port_maxwell_highq_parasitic_20261209/closed_modal，必须有 contract.json、legal.npz、sealed.npz。也可设置 P5_CAVITY_INPUT 指向这三件文件的父目录。脚本复用下列项目相对路径。

- research/port_maxwell_highq_parasitic_20261209 下的 window.py、geometry.py、score_window.py。
- research/port_maxwell_parasitic_ceiling_break_20261209 下的 acquire.py、design.py、forward.py、fit.py、inverse.py、evaluate.py、network.py。
- research/port_maxwell_vector_20261206 下的 pilot_vec_cavity.py、pilot_yee.py。
- 历史对照读 [VVNA 强对照](../../port_maxwell_vvna_strong_controls_20261210/evidence/scores.csv) 与 [P5 固定双边](../../pm_ext_p5_physics_learning_20261212/cavity/scores.csv)。

在独立工作副本操作。程序会写入本目录下的表和图。P5V2_CAVITY_OUTPUT 应指向新的数值目录，避免覆盖封存回执。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
K=$U/cavity
export P5V2_CAVITY_OUTPUT=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_replay
python "$K/profile_inr.py"
python -u "$K/engine.py"
python "$K/readout.py"
python "$K/evaluate_closed.py"
python "$K/verify.py"
python "$K/prefix.py"
python "$K/diagnose.py"
python "$K/signed.py"
python "$K/tables.py"
python "$K/plot_closed.py"
```

已有封存数值时，把 P5V2_CAVITY_OUTPUT 设到含 seal.json 的目录，执行最后七行即可。若已有原始 CSV 和误差分解，也可仅重建表和图。materials.npz 与 predictions.npz 的前两轴依次为材料 01…06 与 C、D、B。每件分档 NPZ 内 probes 按原波试步顺序存材料，首项为共同初值。guides 保存各次网络指导量。trace_json 顺次含试步、二次解、神经场及最终回执。计时以进程内函数起点为准，不含导入库，按一次通用模型装配的全额费用扣减每个独立的 210 秒上限。原采集、新站新频读出、文件封装和离线分析另记。所有在线坐标拟合和重试均计入对应臂。

## 本机调度与独立算例

CPU 独立会话分配四次未成功。实际启动各程序在命令前加 `nice -n 19`。拟合逐件串行，交替使用全部六种臂序。单件三臂之间不插入其他求解。物体之间间隔至少两秒，计入整批墙钟，独立记录 inter_case_pause_s。

[独立解析场](profile.json) 取连续非负正弦斜纹乘各向同性高斯包络，再加标准差 .12 的噪声并截去负值。6³、24³ 的输入相对误差为 .4118、.4264，经相同先验后为 .3780、.3375。在 100 个非网格坐标对连续读出作方向微分，自动微分与中心有限差分的整体相对差为 4.64×10⁻⁵ 和 4.96×10⁻⁵。64 步拟合及构造分别耗时 .150 s、2.063 s，进程 CPU .063 s、.778 s。该独立解析信号用于检验连续函数与实现，不能替代目标复波验证。另用已知最优点的 216 维随机正定盒二次问题（140 个活动边界）检查求解，最大坐标偏差 1.36×10⁻¹⁵。


[同件等工作量核账](work.csv) 在启动拟合后补充，限于合法拟合波。按每件三臂末次受理时间、实际正演数和受理步数的各自最小值，查当时已通过审计的点。该表不给前缀材料或留出波打分，不改变任何主端点。

## 追加的逐件数值审计

[增广重算](signed.py) 在全部主分数确定后补充，仅检查已封存的同一组波。H1 取四个活动口和两个接收口构成六口阻抗矩阵，另八口各接单位归一阻抗，在体方程中增加八个电流未知量。转换为六口散射矩阵后读取末两行、前四列。H2 每个新码独立使用 Zₗ=(1+Γₗ)/(1−Γₗ)，开路项按无穷大阻抗处理，将负载与材料耦合直接求解，取四口散射矩阵。两种验证均避开先解完整开路矩阵再做端口消元的原预测路径。每端点 1 次 H1、8 次 H2，18 端点共 162 次。另重放各臂倒数第二个受理点的两组波，记录末步移动，禁止参与端点选择。数值交叉检查共用材料网格、格林算子与端口归一，对共同建模误差不敏感。

用 σ 归一各组复数，m 为该组样本数，取内积 ⟨a,b⟩=Re(aᴴb)/m。c 为跨网项，dᵢ 为估计项，n 为细格无噪预测减带噪留出测量。端点 i 的真实带噪误差为 eᵢ=√⟨dᵢ+c+n,dᵢ+c+n⟩。比较 i 和 j，记 δ=dᵢ−dⱼ。展开平方后两式中相同的 ‖c+n‖ 项消去。

    (eᵢ−eⱼ)(eᵢ+eⱼ) = ⟨δ,dᵢ+dⱼ⟩ + 2⟨δ,c⟩ + 2⟨δ,n⟩

图中各项依次除以 eᵢ+eⱼ，保留符号。验证结果见 [signed.csv](signed.csv)、[signed.json](signed.json) 和 [augmented.csv](augmented.csv)。若两个端点的增广预测与原预测差分别为 a、b，则两条路径的带噪 RMS 差值之差按反三角不等式不超过 rms(a)+rms(b)。报告将此量与绝对净变化比较。末步移动只提供另一种经验尺度，不将不同局部极值、先验选择或累计迭代误差界定为数值舍入误差。

本轮线上程序由 NumPy 的对角只读视图构建 PyTorch 曲率张量，转换后立即克隆，不修改源视图。初次运行有一次只读存储警告。收尾版本在只读 NumPy 输入时先复制，张量调用不变。原运行文件在数值目录 implicit_frozen.py。[独立只读输入重放](check_copy.py) 从该目录加载原文件，固定 216 个体素的输出全部逐位一致，见 [copy_test.json](copy_test.json)。本次交付修正汇总表中体积比的表述。体积比只记数值和差量，低于 1 时继续下降不代表恢复更好，故不计“体积比越小越优”的件数。材料分数、复波、时间与入选端点均未变化。
