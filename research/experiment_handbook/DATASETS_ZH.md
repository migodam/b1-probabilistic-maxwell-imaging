# 数据来源、材料身份与设计缺口

**研究中能否把两行当作两个独立样本，取决于它们是不是两件独立的材料。** 目录有 2,728 条观测或索引记录，其中 1,536 条为 R8 训练材料、192 条为验证材料。其余还包含不同布阵、源数、网格和重启。同一文件可能保存整个 split。对跨数据族的材料，先追到 parent，再计算独立对象数。

## 来源与首选用途

|来源|有代表性的资产|适合研究什么|复用时要保留什么|
|---|---|---|---|
|项目自建的二维强散射|R2/FBG 高对比；R4 六件、R7 主组及 targeted、R10 的 24 件；R11 的 48 件和带 matched 对照的跨网格 8 件|材料反馈机制、故障复盘、固定初值与可访问的材料区域|从带噪观测文件读当时的测量；区分历史开发对象与当时的独立设计。b20d、7b8d 等历史弯条不能反复充当盲样本|
|项目自建的 R12–R14 队列|R12 开发 6、确认 24、坏终点 3、NN 4；R13 独立 48，R14 独立 24|同起点救援、双度量动力学、A+ 对强基线；材料、物理场和辅助状态有各自身份|R12 的 B 组沿用原 24 件，R14 exposed48 沿用 R13；同一观测重启属于后续配对|
|项目自建的阵列与角度实验|SRAP 独立 24×7 个二维视图；附加 8×4 个；12 件三维材料各用平面阵和半球阵|ε、源类型及收发侧配置影响；同材料多阵列比较|二维各主阵均为 10 发×20 收；平面波与线源有物理差别。三维 8 个源位置、16 个收位置，双极化产生 16 列和 32 行；24³ 生成、12³ 反演|
|固定 Green 的材料峰值排除| `z_alg_secant_sector_inertia` 复用 R10 环、Austria 和 SRAP 的 5 份观测，涉及 4 份旧材料|比较所有像素介电对比度不超过同一上限时的残差下界|主扫描上限至 4，无新增排除。上限 5 的严格结果来自同一旧环的机制扩展，像素位置未知。[数据与证书](../z_alg_secant_tasks/multiple-illuminations.html)|
|固定 Green 的镜像与旋转回放| `z_alg_secant_reflection` 汇集原 R10 24、Austria 1 和 SRAP 204 份视图，共 58 份材料|比较镜像材料能否同时解释同一保存复场，以及发射组何时足以判定|这些是历史合成观测的派生回放。按原材料和视图 ID 配对，保留几何闭合、预设误差和事后同布局前缀三类条件。[数据与复算](https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/z_alg_secant_tasks/highdim/reflection/README_ZH.md)|
|外部论文设计，本项目独立实现及生成|2016 NIE 的 Austria，2019 CIE 的四立方体、包覆体、空心体与棒|对应原论文的物理和算法复现程度、尺度迁移|Austria 150²→32²、20 平面波×40 接收；三维按目标实际电尺寸区分原尺寸运行与缩尺实验。逐项标出原作者数据、代码和本项目重实现的来源|
|Institut Fresnel 的真实测量|2001 与 2005 本地各 8 个原始 `.exp` 文件。2005 常用 FoamTwinDielTM、FoamDielIntTM、FoamDielExtTM；另有同一实物多个数据拆分|实测适配、未见复场预测、结构与重建稳定性|保留文件、频率、极化、校准、实物配置及具体源收 mask；Twin/Int/Ext 主组为 3 个实物配置，6 个条件不构成 6 件实物。复用原数据获取方式|
|训练、验证及特殊表示|R8 NN 的 1,536/192/42；FBG 两批确认；Z-ALG 九数字，P3L N/P 各九个表示目标|初值转接、表示能力、有限模型可辨识性、历史字形回归|训练材料和测试材料分组；通道/噪声变体跟随材料。字体、真支撑和离线最佳候选只能用于生成或事后分析|
|特定材料类和物理先验|A17 限孔径 8 个复材料，两种收法；Z-ALG R15 8 个缺陷设计加空板的两类已知宿主|固定秩的投影交换、复材料、共同色散或已知宿主的多频选频|A17 这次复核用 2% 复噪声；MAX-STRUCT 压力测试用 10%。不同宿主/色散设定改变了逆问题|

每个登记项的 `origin`、`kind`、`role`、`online_fields`、`access` 与 `source` 分别给出出身、证据类型、合法用途、可用输入、获取方式和实证来源。个别老文件的物理对象沿革缺失，`object_id` 留空，查询显示“聚类待核”。[数据合同](COHORTS.csv) · [完整观测 ID 和 parent](OBSERVATIONS.csv)

## 数据设计本身限制了哪些结论

1. **孔径与跨网格纠缠。** 从两份已公开 manifest 交叉计数。R13 的 12/48 跨网格对象全部用全环；16/48 半环对象全部同网格，且固定 12 发×24 收。R14 的 4/24 跨网格中只有 1 件半环，8 件半环也均为 12 发×24 收。两批均缺乏只改接收角度、保持接收数与材料不动的平衡设计。要检验孔径或收发拓扑，用同一材料的布阵实验；需要独立跨网格半环重复时，再针对这个空单元增样。[实际计数](results/design_cells.csv) · [统计代码](summarize_design.py)
2. **物体数、参数量与物理模型同时变化。** P3L 的字形可在不同材料参数化下各自生成，64 或 256 个表示系数和 576 个自由像素的成功率不能合并。已知正介电宿主中的笔画也不一定等于相对自由空间的物理支撑。R8 的 42 个 NN 测试对象含 24 个同分布、12 个家族外和 6 个跨网格，后续三个条件要分别解释；不能把 42 件统称跨网格泛化。
3. **噪声与数据误差不是一个来源。** Austria 和 SRAP 二维按该布阵信号范数加入定能量复噪声。换阵列通常会换测量和噪声实现。R13 的 CN99 用噪声模型和有效复数据维数定球，跨网格建模偏差不在该噪声球保证内。实测另有源标定、接收相位、位置和二维近似误差；直接套用 synthetic CN99 会误判搜索失败。
4. **外部效度受物理覆盖限制。** SRAP 的 24 件二维材料在七个阵列上配对，支持具体阵列和噪声条件下的结果。Fresnel 的三件介质实物无法估计广泛的硬件泛化；三维平面/半球是项目自建的有限精度矢量仿真。应并列报告实测、三维与跨网格的证据，各自保留分母。[Fresnel 与三维端口实查](WALKTHROUGHS_ZH.md)

## 取数和扩充

先在数据族内挑选**完整观测 ID**。例如，`r12_paired_restart / A__r10_twod_0001` 定位历史环的公共重启包，`srap_vector12 / hemi_00` 和 `plane_grid_00` 共享物体但测量不同。父运行的封存材料也是输入的一部分。NN 实验需另外登记 weights、特征算子、训练家族以及是否重建合法电流。缺文件时按登记的 Release 或数据持有方取回到外置盘；变量名和末四位相同不足以拼接两个对象。

有的早期“public”包同时存有 `clean_Y` 或生成元数据。在线入口只提取该轮约定的带噪 `Y`、几何、合法输入和先验，按字段传给求解器。训练标签留在训练加载器，实测留出列在求解器之外，预测封存后再加载评分字段。R8 三维和 R15 已知宿主历史包尤其需要查明 actual key。[基线错题 E11、E15](BASELINES_AND_ERRATA_ZH.md)

确需新数据时，先写出已有库缺的因素、要改变的一个或几个独立轴、配对与聚类方式。将算法、种子或种子生成规则、在线选择和预算冻结后生成确认测量；登记对象、观测、继承或新生成关系以及冻结路径。已看过的确认结果在下一轮可用于诊断和定方法，后续检验其推广能力需要独立材料。数据规模由要区分的效应和变异决定。

### 物理重构的配对观测

`zalg_phys_array6` 登记六件已曝光的 optfresh 原生材料，共 96 个阵列和噪声条件，其中 12 个沿用旧的 10×20 数据与半径。四档发射数共用相同总入射能流，1%/2% 按同方向配对。另有 `zalg_phys_compact1` 的一件电紧凑物体和四个噪声球，以及 `zalg_phys_born_weak2` 的两件弱反差材料和六个读数。对应暗室表复用 Fresnel 与 Manitoba 的原始采集，逐频条件不增记实物。 [观测及获取方法](../z_alg_optical_inertia/physical_revision/REPRODUCE.md) · [登记表](OBSERVATIONS.csv)

## 固定损耗角的有损方法对照

| 登记项 | 独立材料与配对 | 原始读数取法 |
|---|---|---|
| zalg_unified_loss_finite4 | 12² 新四件，0.6 m 与 1.25 m 各两件。另有两个取同组第一件实部 \(1/8\) 的配对低峰控制。三个损耗角合计 18 份读数。 | finite_0_inputs.npz 和 finite_1_inputs.npz 内按完整观测 ID 取 Y，同名 JSON 给半径。 |
| zalg_unified_loss_native6 | 原生 96² 的六件 optfresh 已曝光实部，另有 optfresh_01 的 \(1/8\) 低峰控制。三个损耗角合计 21 份读数。 | native_inputs.npz 内按完整观测 ID 取 Y，native.json 给半径，收发和 Green 沿用 v3。 |
| zalg_unified_disk_control1 | 一个独立无损低峰盘体，一份 2% 观测，另存同一观察的名义干净中心。 | 同名 NPZ 的 Y 为带噪读数，Y_clean 与材料、候选电流供离线核验。 |

损耗角、噪声方向和测试上限都在配对层。每个非零损耗角重新生成真实离散全波复读数，旧无损读数只用于确认材料与几何沿革。缩放控制属于其原独立形状簇，不增加独立材料数。新数据验证二维离散方法，未设置成像、定位、跨网格或实测泛化测试。[冻结方法](../z_alg_optical_inertia/ip_unified/numerics/loss/FREEZE.md) · [复现与数组](../z_alg_optical_inertia/ip_unified/REPRODUCE.md)

## 真实分支盒、同支撑盘体与有符号生成池

新登记含四件开发、八件专门留出、四件弱中等几何、两个原生位置和一个 32² 对照。历史三件学习模型测试材料以原算子重放，使用 1% 容差的干净场。两次幅度复用与 37 个暗室频率视图按原物体计数。所有观测 ID 以及哪些候选含有真实材料，见[材料与观测总登记](../z_alg_optical_inertia/ip_guided_v4/benchmark/objects.csv)。

## 感应电流网络的独立端口验收

同一 96 件材料和 22 条 Fresnel 观测上的电流域训练、两条长物理基线、实际重复墙钟与新增双网格对照。 [Track C 实验与复现](../hc_cie_large_scale_20261130/track_C/)

<!-- VA_CIE_PART1_20261201 -->
Part 1 新登记 20 件独立细网格材料、七件开发材料和 148 套祖传观测。历史 56 套仍使用原复场与端口，逆网格重建为 16²。实测按既定未见源及未见接收分别计分。 [Part 1 报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/)

## Track 3 独立闭环、空腔与梯度材料

本轮登记 20 件预先未知的 2–4λ 材料及各自末频训练观测。实际采集资格 20/20。原复场在细网得到。32²/48² 反演和独立交叉端口评分分档。Austria、96 件历史回归、6/8λ 与五件 Fresnel 实物继承原登记。 [第三线数据及报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/carve_isp_20261201/track3_flow_topological_carving/)

<!-- MIMO_INVFREE_CIE_20261201 -->

## 完整局域加载端口的盲成像

12 件 SRAP 材料的 96 套新局域端口观测进入主检验，另外 32 套为公开结构范例，8 套为同一闭壳的空阵列调谐压力。外层强互耦并有未知被动漂移。完整拟合方阵以外另留出八个理想接收位置。 [报告与观测恢复](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/)

<!-- tm_scattering_pathology_20261202 -->
## 六件二维 TM 跨网格病理样本

5 件解析合成材料及 1 个重定标的 Austria 公开模板，每件满环和右半环配对。方脉冲 96² 生成，圆盘 32² 反演。原数据为完整复场，另保存已知宿主下的删改观测及未参与反演的 8 源×16 收。 [冻结设计](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/protocol.html) · [原数组](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202)

<!-- LOSS_DISPERSION_20261202 -->

## 导电损耗和 Debye 的配对全波观测

四件解析标本使用同一六频阵列、入射能量与绝对复噪声。D 读取同一份 C 的复场。3 GHz 终频控制与虚拟复波数有单独观测 ID。多份视图按同一几何配对。 [冻结材料和复算](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/multifrequency_loss_dispersion_20261202/reproduce.html)

<!-- BASE_POLARIZATION_TMTE5_20261202 -->

## 形状和极化配对

`base_polarization_tmte5_20261202` 把五件材料做成十份分极化观测。24²／32²、材料基、离散状态和反演方法共用同一组冻结读数。先有纯前向投影与奇异谱，再用同一数据跑反演。[观测、复场和生成器](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202)

<!-- TM_INFORMATION_BOUNDARY_20261202 -->

## 电尺寸和同侧角度配对

`tm_boundary_core4_20261202` 为 1、2.5、4、6λ 的完整噪声和孔径交叉。`tm_boundary_relay4_20261202` 为同四件材料和同装置的 11 个附加频点。每件材料只计一次。主生成 144²，附加频点 96² 或 120²，错位源与接收只供评分。 [完整 ID 和来源](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/reproduce.html)

<!-- SELECTIVE_VIRTUAL_LOSS_20261202 -->

## 材料选择性虚损的固定无损观测

Austria 四档强度、全环与半环在父材料内配对。原频端口、噪声与阶段数据分开。 [数据与复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/selective_virtual_loss_20261202/reproduce.html)

<!-- SUBCELL_INTERFACE_INVERSION_20261202 -->

## 亚像元正演和盲反演的派生视图

本研究的训练复场和留出沿用 base_polarization_tmte5_20261202。发布包的化名观测与索引可核对原 ID。化名、方法、极化和两起点不增加独立材料数。[复现资料](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/subcell-interface-inversion-20261202)


<!-- VA_CIE_PART2_20261201 -->
Part 2 提供真实 1λ 起点的 6λ–8λ 多频观测。两个末频组各 12 件材料，正式组共有 132 个已审计频带。 [原报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)

<!-- DIR5_POWER_SWITCH_20261202 -->

## Dir5 功率及内加载读数

无相位功率重建使用 Austria 六条件、16 件新强散射、官方 Fresnel 五配置。射频支线在 12 件 SRAP 上区分外部终端与可触及的内侧并联。 查询 `dir5_fresh16_power_20261202`、`dir5_austria_power_20261202`、`dir5_fresnel_power_20261202` 与 `dir5_srap12_shunted_rf_20261202`。 [完整观测与复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir5_phaseless_and_rf_cal/reproduce.html)

<!-- DIR2_DEBYE_CONFIRM_20261202 -->

## 五频闭壳异弛豫弱核确认数据

DIR2 的 16 个独立有核宿主已有六件同壳阴性，病灶发生位置与实际浴漂移不进训练。四种视图和五频按宿主配对。 [主报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir2_multifreq_debye_weak_core_20261202/) · [复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir2-multifreq-debye-20261202)

<!-- DIR3_SAMPLING_ROUTED_AP_20261202 -->

## 原频采样与路由的有限孔径回放

`dir3_sampling_routed_ap_20261202` 登记 215 个完整观测 ID。20 条 Part 1 的 120° 动用原细网洁净场与同向裁剪噪声。暗室用五件实物的 22 套配置，按发收角色及物理端口去互易，源收双留出有原 `.exp` 的本地重建入口。 [数据来源](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/data.html) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/reproduce.html)

<!-- DIR1_BIE_DUALPOL_INTERFACE_20261202 -->

## 双极化的 16 件独立界面材料

用 dir1_bie_fresh16 查观察 ID。每件材料做全环与半环、5% 与 10% 的四个配对条件，共用双留出。历史和实测另登记为 dir1_bie_hist5 和 dir1_bie_fresnel5。[观察合同和代码](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/reproduce.html)

<!-- CAYLEY_FIXEDPOINT_20261202 -->
## 固定背景 Cayley 冻结配对

cayley_fixedpoint_crucible_20261202 保留原证书闭壳、Austria、弱核和纯宿主对照、Fresnel 的来源和派生掩码。两个新低频实测视图从官方 2+4 GHz 读取相同端口折叠。 8λ 留在不可确认的资格记录。 [逐案表](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/cases.html)

<!-- phaseflow_rytov_dbim_20261203 -->

## Phase-Flow 冻结观测

phaseflow_gate1_20261203 复用官方 Fresnel 全带与真实掩码、Cayley 合成与 Part 2 的 6λ／96² TAP 训练折。 [条件与逐案图](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir1_phaseflow_sdri/cases.html)

<!-- LAPLACIAN_SOM_20261203 -->

## Laplacian SOM 固定材料控制

两件历史几何构成 16 条离线派生读数。24²/32²、0%/2%、闭壳真峰与孔径均在物体内配对。在线四臂读取父研究原有 12 份名义 10% 观测。 [本轮合同与数组](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/laplacian_som_decisive_20261203/reproduce.html)


## 2／4 端口 VNA 合成板波

每种口数三件独立 RLC 耦合电路，已曝光。温漂、寄生、频点和外载按同件配对。`pmhw09_n2`、`pmhw09_n4` 给出观测版本、合法波和隔离的盲评分。H-1 到 H-4 尚待台架，勿把仿真数据标作实物。 [数据及源](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_hardware_bench_20261209/reproduce.html)


<!-- PaperB_absolute_20261216 -->
## Paper B　场解辨析

pb_absolute_20261216 记录 824 个矩阵工况，沿用原参考球和空场，不增加盲测件。 [研究结果](../paper_b_absolute_spectrum_20261216/index.html) · [复现](../paper_b_absolute_spectrum_20261216/handoff.html)


<!-- abc_mechanism_20261216 -->
## 标准偏差与两面验证

abc_lc_20261216 和 abc_ports_20261216 复用 12 对器件与一个微带模型。A、B 复用原观测 ID。 [研究结果](../abc_mechanism_audit_20261216/index.html) · [复现](../abc_mechanism_audit_20261216/handoff.html)
