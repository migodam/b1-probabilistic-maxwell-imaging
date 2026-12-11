# D · Fresnel 三维实物复波复核

在 Institut Fresnel 消声室的三件实物上，**210 秒内的 3D FFT-CIE-I 带外跨极化预测与零场预测几乎相同**。Chaumet–Belkebir CG 在 TwoCubes 和 CubeSpheres 上将官方数据的误差降到 **90.71% 和 84.65%**，Cylinder 仍为 **102.13%**。把原封存材料放到 48³ 网格重算，三个差距基本保留。Cylinder 的独立诊断把有效高度估在 **+36.75 mm**，修正摆位后最高名义体积 IoU 达 **0.819**，而同一候选的带外跨极化误差升至 **161.17%**。这组开放域实测裁决的是三维材料反演和留出复波预测，PCB 耦合、结构化 nuisance 消除和实机校准有各自的证据要求。[全部复算表](evidence/d_fresnel_summary.csv) · [带外比较 PDF](figures/d_fresnel_heldout_comparison.pdf) · [采集论文](https://doi.org/10.1088/0266-5611/25/2/024001)

V6 报告聚焦端口模型和硬件方案。本节补入外部台架的实测比较。核验从八个 IOP 原始 `.exp` 文件、25 个封存 24³ 候选、12 个封存 48³ 正演及冻结仪器参数开始。复波评分直接拼合五列物理键，与原实测复数相减。材料直接从封存数组评分和出图。训练波形档案只有原拟合标量，因此使用封存材料和原正演合同在本机独立重解。25 臂的 325 个训练频点均通过原状态残差门，13 频合计相对误差与 T4 档案的最大绝对差为 **5.22×10⁻⁷**。历史计时、停因、实际算子费用及 GPU 原方程残差来自各臂原始收据，CPU 重算另计。[观测与分臂出处](evidence/d_fresnel_provenance.json) · [独立评分入口](d_fresnel_audit.py) · [训练波重解入口](d_fresnel_forward.py)

## 实测来源和盲性

PP 指同极化，TP 指跨极化。Geffrin 和 Sabouroux 发布的 2009 年实验在半径 1.796 m 的阵面上采集 81 个发射方向，接收位于赤道。每个源只有 36 个方位中的 27 个实际接收方向。原文件每件、每极化各有 45,927 行。矩阵中没有采集的收发组合从评分中排除。PP 的官方精确零是饱和标志，对两种视图使用同一剔除掩码。以 `fresnel3d_iop2009_pp13_tp5_20261208` 为数据族，六个完整观测 ID 是 `fresnel3d_{TwoCubes|Cylinder|CubeSpheres}_{iop_processed|raw_difference}`。同一个物体的官方和原始差波是配对观测，独立实物数为 **3**。[实验论文 §2、§5](https://doi.org/10.1088/0266-5611/25/2/024001) · [数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data) · [逐键掩码 NPZ](evidence/d_fresnel_keyed_masks.npz) · [逐频计数](evidence/d_fresnel_masks.csv)

| 反演可见性 | 频率 GHz | TwoCubes | Cylinder | CubeSpheres |
|---|---|---:|---:|---:|
| PP 训练 | 4.00–7.25，间隔 0.25，排除 5.25 | 28,107 | 28,037 | 28,081 |
| 同频 TP 留出 | 上列 13 个频点 | 28,431 | 28,431 | 28,431 |
| 带内 PP 留出 | 5.25 | 2,151 | 2,151 | 2,151 |
| 带内 TP 留出 | 5.25 | 2,187 | 2,187 | 2,187 |
| 带外 PP 留出 | 7.50、7.75、8.00 | 6,534 | 6,506 | 6,519 |
| 带外 TP 留出 | 7.50、7.75、8.00 | 6,561 | 6,561 | 6,561 |

在线归档 ZIP 的 16 项逐字段核对通过。每个目标文件只含训练复波及合法键，预测文件只含 **45,927 个键**，评分端另外持有留出复波。在线材料保存后才启动留出预测，留出评分入口要求封存收据、材料和预测全部存在。本轮在公开队列上复核现有封存件。盲性指**对指定目标的频率和极化复波留出**，源/接收角度仍可在训练中出现，物体类别和尺寸论文早已公开，主盒的选取也采用了覆盖标称目标的常识。后续 Cylinder 已曝光诊断原样标注。[掩码图 PDF](figures/d_fresnel_masks.pdf) · [在线及评分合同](../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md)

### 两层仪器处理

**发布者的处理。** 官方末两列取自作者处理后的散射场。Geffrin–Sabouroux §3 先利用已测散射场的角谱带宽，为每个源和目标摆位估计漂移，再用 **70 mm 金属球**的赤道 PP 测量和 Mie 解来估各频的单个复标定系数，转用于包括 TP 在内的整套测量。官方 PP 拟合与 TP 评分继承这套发布者处理，漂移处理也发生在本地分割之前。因此官方评分验证的是**处理后目标复波的留出预测**，原始差波支路直接用总场减空场检验主要结论是否依赖发布者校正，两支共用饱和标志。[发布者 §3 原始处理](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/pdf#page=8)

**本地标准件转移。** 本地两套视图的仪器模型只用同一独立标准 TwoSpheres，两个直径 50 mm、相对介电常数 2.6 的相切球。每频以独立双球多极解和合法标准训练角拟合 PP 复增益、TP 复增益和同址 PP→TP 泄漏项。训练掩码排除任何属于开发或留出源、接收扇区的行，具有留出源和留出接收方位的交集才用于标准件检验。采用原文件角、取物理波的共轭和平面波入射。在线时按频率键取冻结的系数，带内、带外和 TP 可以使用在**标准件**上已经观察并校准过的相应仪器通道。三件测试物体的增益由标准件直接转移。用原标准件复波、存档多极预测和训练掩码逐频重做回归，两个视图的 21 频复系数与部署 JSON 完全一致。标准件 21 频等权平均角度留出误差，官方 PP/TP 为 **23.13%/30.78%**，原始差波为 **23.08%/30.70%**。官方版三个带外频点物理零通道扣除泄漏后的复 RMS 为 **0.00113–0.00161**，包含仪器、环境和模型误差，作为读数尺度。档案缺少本队列逐通道重复空场，噪声归一化及整机噪声置信区间留空。[逐频回归及留角复算](evidence/d_fresnel_standard.csv) · [原 TwoSpheres 合同](../port_maxwell_gpu_fresnel_20261207/refine/TWOSPHERES_ZH.md)

## 共同合同与实际停机

主比较共享 160 mm 反演盒、24³ 网格、空气起点、全频统一各向同性实介电常数区间 [1, 8] 和零损耗、同一训练键和仪器模型。正演使用含立方自项与近单元积分的自由空间并矢体积分方程 `J = χ(Einc + GJ)`，平面波入射、有限距离接收，并在每个预测状态检查未移位原方程 FP64 相对残差 ≤ 10⁻⁵。三条主臂使用相同原传播算子与带回收的对角状态后端。Colab 回收第一张 T4 时已封存官方 TwoCubes 的 DBIM–LM 和 CIE-I。其余主臂在第二张同型号 T4 串行完成，因此 TwoCubes 的 CIE-I 与 CG 用时属于同型号跨会话比较。FFT-CIE-I 的迭代本身保留逐源掩码、确定性电流子空间和两阶段 Fourier 先验，用物理重解检查候选。Chaumet–Belkebir CG 使用原固定激发场更新思想，按共同 VIE、被动实材料盒和投影实 PR+ 进行适配，沿试探方向进行原方程重解。DBIM–LM 与该 CG 同享 ridge 5×10⁻⁵ 和平滑 10⁻³。由此可比较共同物理下的**整条方法路径**。目标函数、辅助表示和先验仍因方法而异。Chaumet–Belkebir 2009 原文的弱耦合偶极子、5 mm 网格、125 mm 盒、反传起点、QMR 和 200 步终点属于另一套合同。[CIE-I 原论文](https://www.mdpi.com/2313-433X/5/2/27) · [Chaumet–Belkebir 原论文](https://doi.org/10.1088/0266-5611/25/2/024003) · [共同 CIE-I 合同](../port_maxwell_gpu_fresnel_20261207/refine/CIE3D_CONTRACT.md) · [共同 Chaumet 合同](../port_maxwell_gpu_fresnel_20261207/refine/CHAUMET_CG_CONTRACT.md)

**210 秒为候选接纳截止**。超时试探的花费保留，返回的材料来自预算内合格检查点。官方观测上 CIE-I 三件均在第一 Fourier 阶段完成 10 步后因墙钟终止，分别接纳 4、1、4 个审计候选，正式第二阶段和原论文系数停机需要更长预算。官方 Chaumet–Belkebir CG 实际接纳 3、4、3 次材料步，均因时间终止。CIE-I 的实际拟合/全程为 **218.4–219.6 s / 271.7–273.9 s**，Chaumet 为 **210.8–217.8 s / 264.8–269.3 s**。全程包括训练、拒绝或迟到的试探、同步及封存波形重解。实际算子计数按三分量卷积处理列数，账本列出预条件、FP64 原残差及填充。续推含两种网格，单列卷积成本不同，解释时同时看墙钟。表中用时从读入已标准化数据开始，历史标准件定标在此之前共用。主几何共用物理频率及精度，表中的 GPU 时间只对应这轮记录和相应预算。[时间、停因、卷积列及细网格额外成本](evidence/d_fresnel_summary.csv)

## 主结果

公式中 `pᵢ` 是真物理端口的封存复预测，`yᵢ` 是同键实测复数。复波误差用 `√[Σ|pᵢ − yᵢ|²/Σ|yᵢ|²]`，绝对复 RMS 用 `√[Σ|pᵢ − yᵢ|²/n]`。合计聚合能量，因此每个频率的贡献由该频实际波能决定。零场预测的相对 L₂ 为 100%。材料误差为独立计算的全盒实对比度相对 L₂。IoU 用实际相交体积，预测支撑阈值为 `Re(εᵣ) − 1 ≥ 0.5`。

| 目标 | 210 s 共同合同 | 官方带外 TP，24³ | 官方带外 TP，48³ 正演 | 原始差波带外 TP，24³ | 官方材料误差 | 官方体积 IoU |
|---|---|---:|---:|---:|---:|---:|
| TwoCubes | 3D FFT-CIE-I | 99.85% | 99.84% | 99.94% | 95.47% | 0.000 |
| TwoCubes | Chaumet–Belkebir CG | 90.71% | 90.53% | 89.93% | 72.06% | 0.057 |
| TwoCubes | DBIM–LM 续推 | 54.55% | 55.70% | — | 39.54% | 0.715 |
| Cylinder | 3D FFT-CIE-I | 100.20% | 100.20% | 100.19% | 99.67% | 0.000 |
| Cylinder | Chaumet–Belkebir CG | 102.13% | 102.10% | 101.76% | 97.51% | 0.000 |
| Cylinder | DBIM–LM 续推 | 104.08% | 104.34% | — | 97.90% | 0.080 |
| CubeSpheres | 3D FFT-CIE-I | 100.11% | 100.11% | 99.76% | 93.89% | 0.000 |
| CubeSpheres | Chaumet–Belkebir CG | 84.65% | 84.01% | 79.55% | 70.63% | 0.208 |
| CubeSpheres | DBIM–LM 续推 | 54.15% | 52.97% | — | 62.00% | 0.414 |

官方 24³ 上，Chaumet 相对 CIE-I 的带外 TP 误差变化按三件靶依次是 **−9.13、+1.93、−15.46 个百分点**。原始差波下为 **−10.01、+1.58、−20.21 个百分点**。Cylinder 两法都超过零预测，差值仅区分这两种失败的程度。官方两件改善的 CG 预测对应绝对复 RMS **0.00224、0.00206**，Cylinder 对应 **0.00544**。DBIM 续推对前两种可成像几何的成功和 Cylinder 的失败同时保留。独立样本数为三。这些配对差和逐频值给出当前队列的敏感性，整体成功率与普适方法排序无法由该队列估计。[各臂全部留出组、绝对复 RMS 和逐频差异](evidence/d_fresnel_waves.csv) · [对照数据总结表](evidence/d_fresnel_summary.csv)

**24³ 和 48³ 的实际含义。** 全部反演材料都来自 24³。48³ 收据仅覆盖官方 7.50、7.75、8.00 GHz TP，把已封存材料逐体素复制到八个子单元，再用原物理重新解波。共 12 臂，细网格读出额外 **17.4–25.9 s**。逐 2×2×2 子格抽回验证材料完全相同，显示轮廓在同一物理坐标处重合。原主比较最大历史 24³/48³ 原 VIE 残差分别是 **8.51×10⁻⁶ / 3.99×10⁻⁶**。加入曝光后的三条平移盒复核，24³ 最大残差为 **9.81×10⁻⁶**。48³ 有效验证的是正演网格敏感性，细网格指标以 24³ 材料固定为条件。[全部读出及分组分数](evidence/d_fresnel_summary.csv)

另对官方 TwoCubes 的 7.50 GHz TP 做逐复数交叉核验。两种材料的 CPU 重解相对 T4 封存预测差为 **3.09×10⁻⁷**（CIE-I）和 **5.07×10⁻⁶**（CG），CPU 原状态残差分别为 **8.43×10⁻⁸** 和 **9.70×10⁻⁷**。[CPU 与 T4 真端口逐波对照](evidence/d_fresnel_cpu_t4_holdout.csv)

## 标称几何、三切面和不确定性

| 实物 | 主标称参考 | 固定切面位置 (x₀, y₀, z₀) | 其他固定读法 |
|---|---|---|---|
| TwoCubes | 边长均 25 mm，中心 (+12.5, −12.5, 37.5) 与 (−12.5, +12.5, 62.5) mm，图示 εᵣ′ = 2.35 | (12.5, −12.5, 37.5) mm | 目录给 2.30。Chaumet 图注另有两块 (x,y) 符号互换的读法。 |
| Cylinder | 长度、直径均 80 mm，εᵣ′ = 3.05，轴为 (x)，原冻结参考取原点中心 | (0, 0, 0) mm | Chaumet 图的 (y) 轴读法，独立有效高度 +36.75 mm。 |
| CubeSpheres | 27 个半径 7.95 mm 的球，εᵣ′ = 2.60，(x,y) 球心为 −15.9、0、+15.9 mm，(z) 层为 0、15.9、31.8 mm | (0, 0, 15.9) mm | 47.6 mm 外接盒作为包络敏感性，球体并集作为主参考。 |

几何参考来自发表资料，介电实部来自发布者的 EpsiMu 材料测量。逐体素材料和工件装夹误差缺少归档测量。材料分数用名义物体在各单元的真实占比分数，并在纯目标内部和纯背景各自计算误差。立方体占比解析求交，圆柱和球采用每轴八子格中点求积。24³ 网格按同一几何评分的盒内体积 IoU 上限分别约为 TwoCubes **0.741**、Cylinder **0.938**、CubeSpheres **0.586**。阈值敏感性使用 `χ≥0.25/0.50/1.00`。例如官方 TwoCubes 的 CG 在三个阈值下 IoU 分别为 **0.597、0.057、0.000**，主要表明位置与幅值评价应放在同一张表。几何替代、材料内部及背景误差和三切面面积 IoU 均可逐行查阅。[原作者图 5–7](https://doi.org/10.1088/0266-5611/25/2/024001) · [Institut Fresnel 目录](https://www.fresnel.fr/3Ddatabase/parameters.php) · [Chaumet–Belkebir 图 1、6、8](https://www.fresnel.fr/perso/chaumet/articlepdf/Chaumet_IP_09.pdf) · [形态分数与敏感性](evidence/d_fresnel_material.csv)

下列英文图统一显示实相对介电常数 **[1, 4]** 和毫米物理坐标，超过色标上界的数值保留在数组及表中。虚线为标称几何，三切面同时呈现两个反演方法的 24³ 材料及其 48³ 正演网格表示，另附 DBIM–LM 续推参考。

- **TwoCubes** [矢量 PDF](figures/d_fresnel_twocubes_slices.pdf) · [600 dpi PNG](figures/d_fresnel_twocubes_slices.png)
- **Cylinder** [矢量 PDF](figures/d_fresnel_cylinder_slices.pdf) · [600 dpi PNG](figures/d_fresnel_cylinder_slices.png)
- **CubeSpheres** [矢量 PDF](figures/d_fresnel_cubespheres_slices.pdf) · [600 dpi PNG](figures/d_fresnel_cubespheres_slices.png)
- **带外复波和名义 IoU** [矢量 PDF](figures/d_fresnel_heldout_comparison.pdf) · [600 dpi PNG](figures/d_fresnel_heldout_comparison.png)
- **训练和留出掩码** [矢量 PDF](figures/d_fresnel_masks.pdf) · [600 dpi PNG](figures/d_fresnel_masks.png)

## Cylinder 失配及后续复核

**先确定原假设为何失败。** 一个以扫描赤道面为镜面对称的材料向相同收点散射时，按原 PP 极化约定，镜像入射对得到相同预测 p。每对至少承担 `½|y₊ − y₋|²` 的不可消除误差能量。直接用 13 频训练实测中的 **12,555 对** 求和，再按全部训练波能归一，居中镜面对称类的误差下界为官方 **71.42%**、原始差波 **69.73%**。用 4–5 GHz 的镜像相位拟合高度，两视图均取 **+36.75 mm**。删掉五个训练估高频点中的任一个，高度仍在 **36.50–36.75 mm**。官方低频成对误差从 **103.95%** 降至 **20.23%**。公开标尺 TwoSpheres 同式给 **−2.25 mm**。TwoCubes 的分层块不满足单镜面对称，最优高度的成对误差仍达 **70.98%**。约 0.25 mm 是局部敏感性，绝对装夹高度还受位置、近场及模型误差限制。[镜像配对、逐频曲线与删频敏感性](evidence/d_fresnel_cylinder_height.json)

**用发表尺寸做一个独立正演复核。** 固定圆柱直径、长度和 εᵣ′ = 3.05，在实测坐标预测同一组 PP 波。48³ 等效网格 4 GHz 的 (x) 轴模型，只改中心高度，复波误差从 **133.25%** 降至 **20.04%**。同样位移的 (y) 轴模型为 **47.15%**。圆柱外部电流为零，保持格距和点坐标，用含支撑的 80 mm 子盒求解。近邻积分、源收物理坐标和标准增益保持一致。这是曝光后利用已知形状和拟合频点的正演诊断。独立重解覆盖两种格距、两种轴向、两种摆位和四个同极化频点，共 32 条。主摆位在 48³ 等效格距的 5.00、6.00、7.25 GHz 误差分别为 30.15%、40.82%、42.94%。[CPU 独立重解数据](evidence/d_fresnel_nominal_forward.csv)

**未知材料的后续重放复核。** 三个平移盒重放只以公开试验的原训练集拟合材料。第三个候选先在 4 GHz 用通用径向种子和原方程残差纠正恢复目标，再进入原 13 频共同目标，最终材料是通过状态审计的低频起点，联合阶段返回它的预算内起点。CPU 重解复现 4 GHz 的 **13.97%** 和全 13 频的 **63.50%**。该候选的六个高频沿用同一算子，在 2,147 个非零对比度体素上直接分解，再回到整个 24³ 网格检查 FP64 残差，最大为 **5.15×10⁻¹⁰**。它改变了初始化和求解器，因此同居中臂的差不能只归因于高度。三条均在已曝光同一实物上运行，属于诊断，留出分数仍用原封测量和掩码。

| 24³ Cylinder 候选 | 名义 IoU | 5.25 GHz TP | 带外 TP | 全程秒数 |
|---|---:|---:|---:|---:|
| 原居中，续推 | 0.080 | 99.17% | 104.08% | 225.7 |
| 平移，空气起点 | 0.138 | 99.21% | 103.80% | 230.7 |
| 平移，通用径向起点 | 0.041 | 99.01% | 102.99% | 221.2 |
| 平移，4 GHz 起点加原状态缺陷纠正 | 0.819 | 75.10% | 161.17% | 299.1 |

第二条径向起点在细网迁移时，7.25 GHz 原状态残差 **1.06×10⁻⁵** 触发回退。第三条虽改善了轮廓和带内 TP，带外误差能量相对零预测增加 **159.74%**。这份失败在体积图和真实端口评分中同时可见。[位移诊断 PDF](figures/d_fresnel_cylinder_diagnostic.pdf) · [600 dpi PNG](figures/d_fresnel_cylinder_diagnostic.png) · [同坐标切面 PDF](figures/d_fresnel_cylinder_pose_slices.pdf) · [600 dpi PNG](figures/d_fresnel_cylinder_pose_slices.png)

## 复现

脚本使用 NumPy、SciPy 和 Matplotlib，以仓库根目录为工作路径，既有八个原始文件及归档留出、预测和收据放在 `.artifacts/port_maxwell_gpu_fresnel_20261207`。输出只写本轮。逐频 CPU 重解可续接。已知圆柱复算在较高频率使用支撑预条件，并继续按同一原方程核验未移位残差。原历史 48³ 读出复算入口见冻结项目，当前主分从该入口的封存复波直接重算。

```bash
audit=research/port_maxwell_full_audit_remediation_20261211
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$audit/d_fresnel_forward.py" --workers 6
python "$audit/d_fresnel_forward.py" --nominal --workers 2
python "$audit/d_fresnel_forward.py" --workers 2 --held-tone 7500 \
  --case iop_processed/target-01/cie iop_processed/target-01/chaumet
MPLCONFIGDIR=.artifacts/port_maxwell_full_audit_remediation_20261211/d_mpl python "$audit/d_fresnel_audit.py" --plots --require-complete-replays
```

[英文结果表](d_fresnel_tables_en.md) · [物理与冻结资料](../port_maxwell_gpu_fresnel_20261207/refine/FREEZE_ZH.md) · [历史 48³ 重解入口](../port_maxwell_gpu_fresnel_20261207/refine/fresnel_fine_readout.py)
