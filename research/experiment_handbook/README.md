# Maxwell 逆散射实验手册

**下一轮比较 A+、G19、DR 或 CIE，先确定要解释哪一组材料上的差别，再取那一组已保存的观测。** 本手册登记了 62 个数据集、子集及派生视图和 44 个可调用的算子入口，逐项列出生成者、物理合同、训练或曝光史、观测文件和评分入口。另有 28 个可调用的算子入口，以及 15 条可追到原论文、代码和逐例结果的基线勘误。登记更新于 2026-11-22。

[有损材料与有限孔径新比较](../z_alg_optical_inertia/ip_unified/)

[真实分支盒与求解器对照](../z_alg_optical_inertia/ip_guided_v4/)

## 按研究问题取数据

|想回答的问题|先取哪组已有证据|可以做的比较|
|---|---|---|
|A+ 的材料反馈能否救回 CIE 失败的材料？| `r13_fresh48` 的同一 48 个材料；再查 R14 独立 24 件|同对象、相同付费时间前缀、相同选根；比较多救回和丢掉的对象。R13 这批已评分|
|DR 能否离开已有坏终点，NN 的作用能否由 AP 解释？| `r12_paired_restart` 的原始材料及 A/B/C 组父运行|同端点或同 NN 初值，完整物理双场接 AP/DR，G19 从合法辅助状态重启|
|半环优势来自恢复目标还是抑制背景？换阵列是否保持？| `srap_main24` 的七个阵列；`srap_followup8` 的细桥和连续介质|同一材料配对，全图、内部、背景和拓扑分别判读。三维另取 `srap_vector12` 平面阵和半球阵|
|能否复现已有论文，能否预测真实测量？| `r8_austria`、`r8_paper_vector`、`fresnel_2005` 及冻结训练/留出掩码|文献仿真查尺寸、频率、源数与停机；实测查复场校准，按未见源、未见接收分别评分|
|训练一个低成本初值是否划算？| `r8_nn_train`、`r8_nn_validation`、`r8_warm42` 与冻结权重|按材料家族和物理条件分层。把推理、状态转换、后续全波更新与训练摊销分别计费|
|能否不重建整图，直接排除介电对比度全在某一上限内？| `z_alg_secant_sector_inertia` 的五份原有二维合成观测|同上限、同乘子网格比较正定与不定残差下界。R10 旧环的 576 个像素若均不超过 5，严格误差下界约 0.014695，超过原噪声半径 0.010517。[证书与对照](../z_alg_secant_tasks/multiple-illuminations.html)|
|光学定理能否从有限孔径读数约束材料峰值？|[六件新强散射材料，24 份配对观测](../z_alg_optical_inertia/synthetic/public/manifest.json)|同一材料比较全环、半环及 2% / 10% 噪声。先复核 96² 有限模型数据球，再比较实部、光学定理和空间乘子。[实验与复算](../z_alg_optical_inertia/experiments.html)|
|全环噪声变动时还能排除什么峰值？| `z_alg_optical_fullring_paired30` 的 6 件材料和 30 份配对复观测|逐件比对标量、空间乘子、噪声球和高阈值限制。[配对曲线](../z_alg_optical_inertia/submission/noise_curve.html)|
|独立实验室的材料峰值结论如何受校准约束？|`manitoba_eigor2010_dataset1` 的 4 件实物与 28 份频率观测|[校准误差分解与复算](../z_alg_optical_inertia/validation/manitoba.html)|
|能否用较少发射排除镜像材料？| `z_alg_secant_reflection` 中按真实端口闭合的已存带噪视图|预先给定误差上限，按镜像发射组读前缀。152 份合规 SRAP 视图中，同样判定 150 份，逐组 428 次、全批 1,517 次、事后同布局固定前缀 926 次。[中文报告](../z_alg_secant_tasks/index.html)|

[数据集与覆盖缺口](DATASETS_ZH.md) · [其他研究系列及其用途](PROJECT_FAMILIES_ZH.md) · [算子与设备](OPERATORS_ZH.md)

## 三个可以立即查清的问题

在项目根或 B1 完整检出目录运行。查询只定位已有文件。只有网页与代码时，查询会说明取得相应冻结数据的位置。

```bash
python3 research/experiment_handbook/lookup.py r13_fresh48 r13_fresh_0017
python3 research/experiment_handbook/lookup.py srap_vector12 --list-views
python3 research/experiment_handbook/lookup.py --operator measured_ports
```

同一数字尾号不足以标识数据。`r11_independent48` 与 `r13_fresh48` 是两批不同材料。R13 的同批 48 件，在历史联合标准下 CIE 为 30、Dual-CIE 为 32、A+-MM 和 A+-Arc 各为 36、G19 为 30、DR 为 29。R13 中的 12 件跨网格对象全用全环接收，16 件半环全部是同网格。因此这批数据支持 A+ 的配对收益，也给“半环跨网格下仍然有效”留下了明确缺口。[基线与错题本](BASELINES_AND_ERRATA_ZH.md) · [按实际物理条件统计的设计单元](results/design_cells.csv)

SRAP 的 24 件标准半环在 30 秒 raw 口径下有 21 胜、1 平、2 负，配对全图材料相对 L2 中位降幅为 39.1%。其中 18 个胜例的目标内部误差反而变大。逐对象原图显示，轻校正能让 `s2d_010` 出现两个孔，而 `s2d_007` 在同一半环上留下严重高估的粗亮环。选择指标会影响人对这项正结果的理解。[封存预测复算与原图入口](WALKTHROUGHS_ZH.md)

## 从开题到交接

- [实验设计、历史指令与中断恢复](DESIGN_AND_CONTEXT_ZH.md)说明怎样冻结比较、验收子任务、追究失败并续跑。
- [基线与错题本](BASELINES_AND_ERRATA_ZH.md)按“误差如何影响主张”解释 15 个实际问题，附原始来源与可复算结果。
- [四条历史路径和一次配对复算](WALKTHROUGHS_ZH.md)实际走通坏终点、Austria、Fresnel 和三维端口，并从材料数组复算半环收益。
- [磁盘的保存、归档和回收](STORAGE_ZH.md)给出受保护证据、运行暂存和历史副本各自的处理办法。本地历史盘点从 `communication/EXPERIMENT_STORAGE_INDEX.md` 进入。
- [给下一轮 Chat 的入口](CHAT_HANDOFF.md)列出当前可引用判断及继续研究所需文件。

可以在[网页目录](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/catalog.html)按名称、来源与物理类别查找。机器可读的登记表为[数据族和物理合同](COHORTS.csv)、[观测与材料对应表](OBSERVATIONS.csv)和[算子入口表](OPERATORS.csv)。新增数据、算子或改变论文解释的勘误与该轮结果一同登记。

## 感应电流网络的独立端口验收

同一 96 件材料和 22 条 Fresnel 观测上的电流域训练、两条长物理基线、实际重复墙钟与新增双网格对照。 [Track C 实验与复现](../hc_cie_large_scale_20261130/track_C/)

<!-- MIMO_INVFREE_CIE_20261201 -->

## 新登记的完整局域端口观测

用 `python3 research/experiment_handbook/lookup.py mimo_invfree_srap12_20261201 --list-views` 查找完整 ID。 [研究报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/handoff.html)

<!-- tm_scattering_pathology_20261202 -->
## 六件二维 TM 逆散射病理标本

按既定材料删改对检查单频端口能分辨什么，再看经典求解器的电流与材料为何脱节。 用 python3 research/experiment_handbook/lookup.py tm_scattering_pathology_20261202 --list-views 查 12 个完整观测。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/handoff.html)

<!-- LOSS_DISPERSION_20261202 -->

## 多频损耗、Debye 和虚拟吸收

用研究编号 `ld26_loss_dispersion` 查四件解析标本的配对全波观测。各图保存弱核方向、损耗盆和无色散跳频的结构判据。 [研究报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/multifrequency_loss_dispersion_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/multifrequency_loss_dispersion_20261202/handoff.html)

<!-- BASE_POLARIZATION_TMTE5_20261202 -->

## TM／TE 形状与表示基的前向体检

五件连续几何使用独立细网 TM／TE 采集，按共享噪声方向和材料配对。查询 `python3 research/experiment_handbook/lookup.py base_polarization_tmte5_20261202 --list-views`。[报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/base_polarization_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/base_polarization_20261202/handoff.html)

<!-- TM_INFORMATION_BOUNDARY_20261202 -->

## 二维 TM 电尺寸与限孔径相图

按完整观测 ID 查询四件母材料的 144 份主观测和 396 份附加频点观测。[研究报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/handoff.html)

<!-- SELECTIVE_VIRTUAL_LOSS_20261202 -->

## 材料选择性虚拟损耗

查询 `python3 research/experiment_handbook/lookup.py svl26_stage1_tm --list-views`。五件父标本检验固定空气核的显微镜盆与盲解。 [研究报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/selective_virtual_loss_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/selective_virtual_loss_20261202/handoff.html)

<!-- SUBCELL_INTERFACE_INVERSION_20261202 -->

## 32² 亚像元界面全波检验

复用 base_polarization_tmte5_20261202 的五件独立材料，化名轨迹仍对应原十份 TM／TE 观测。闭壳的张量前向和盲恢复分别按两关验收。[报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/subcell_interface_inversion_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/subcell_interface_inversion_20261202/handoff.html)

<!-- PCIE_FFT_TSOM_20261202 -->
## FFT-TSOM 受限电流的九点与精确 FFT Gram

固定材料谱、逐案反演及实际计费复用原无损圆盘核。 [报告](../pcie_fft_tsom_20261202/) · [复现](../pcie_fft_tsom_20261202/reproduce.html)

<!-- DIR5_POWER_SWITCH_20261202 -->

## 无相位功率和 50 Ω 开关

无相位功率重建使用 Austria 六条件、16 件新强散射、官方 Fresnel 五配置。射频支线在 12 件 SRAP 上区分外部终端与可触及的内侧并联。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir5_phaseless_and_rf_cal/) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir5_phaseless_and_rf_cal/reproduce.html)

<!-- DIR2_DEBYE_CONFIRM_20261202 -->

## 多频 Debye 与有损壁内弱核

用 `python3 research/experiment_handbook/lookup.py dir2_debye_confirm_20261202 --list-views` 找到 88 个完整观测。固定端口干扰的条件分析与实际盲定位并列报告。 [主报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir2_multifreq_debye_weak_core_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir2_multifreq_debye_weak_core_20261202/handoff.html)

<!-- DIR3_SAMPLING_ROUTED_AP_20261202 -->

## 原频采样起跳与逐源物理路由

215 条冻结观测比较定量采样、Soft-Visible CIE 与逐源路由 AP。闭壳原频两合同和暗室双留出复算已登记。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/handoff.html)

<!-- DIR1_BIE_DUALPOL_INTERFACE_20261202 -->

## 双极化界面散射

使用匿名带噪训练和独立双留出评估边界积分、Soft-CIE、NIE 和 DBIM。目录含五件历史标本、16 件新材料及五个 Fresnel 装配。[报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/reproduce.html) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/handoff.html)

<!-- PDE_RESPONSE_TSOM_20261202 -->

## PDE 响应增量空间的四层判别

使用 `python3 research/experiment_handbook/lookup.py --operator pde_response_tsom_route_b` 定位。固定秩、仿射锚和原方程，复测九点响应的材料效应。 [报告](../pde_response_tsom_20261202/) · [复现](../pde_response_tsom_20261202/reproduce.html)

<!-- CAYLEY_FIXEDPOINT_20261202 -->
## Cayley 波变量的等价性与门控

查询 cayley_fixedpoint_crucible_20261202 和 cayley_fixedpoint_analytic_20261202 得到完整观测 ID。闭壳真阴性、低频 Fresnel 双频、Part 2 上界均有原频复核。 [主报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/handoff.html)


<!-- VE_HOST_NULLING_20261203 -->
## 宿主消零虚拟实验

查询 ve_host_nulling_tm_single_20261203、ve_host_nulling_ld26_20261203 和 ve_host_nulling_fresnel_20261203。原端口右乘、逐符号 SINR 与闭壳/围柱物理上界配对，随后核验纯宿主和实物双留出。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/ve_host_nulling_20261203/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/ve_host_nulling_20261203/handoff.html)

<!-- EM_IRWRI_TV_GATE01_20261203 -->
## 九点 EM IR-WRI 的原 VIE 门控

用 `python3 research/experiment_handbook/lookup.py em_irwri_tv_gate01_20261203 --list-views` 查询完整观测。原生 PML 与 Huygens 对照、双留出入选材料和解析吸引盆一并登记。 [主报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir3_em_irwri_tv/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir3_em_irwri_tv/handoff.html)

<!-- phaseflow_rytov_dbim_20261203 -->

## Phase-Flow 免解缠复相干

查询 phaseflow_analytic_20261203 与 phaseflow_gate1_20261203 定位两件解析盆和 20 个物理视图。平板增益集中在所检未严重跳周格点，圆柱同预算未扩大。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir1_phaseflow_sdri/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir1_phaseflow_sdri/handoff.html)


<!-- OBSERVATION_X_SERIES_20261206 -->
## 观测驱动 X-Series 的矢量机制见证

查询 `python3 research/experiment_handbook/lookup.py observation_x_series_20261206 --list-views` 定位两个同网格矢量观测。可复算复移位收缩、保留端口的逆级数误差阶和截断材料偏差。 [定理与报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/observation_x_series_20261206/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/observation_x_series_20261206/handoff.html)

<!-- PORT_MAXWELL_VECTOR_20261206 -->

## TE／三维 Port–Maxwell 理论与核验

二维 TE 的首项极化张量、三维张量的镜像奇偶通道、端口反馈的秩不变性及极化环的最小割均附推导和复算。先导数据查询 **pmv2d_ellipse_pilot_20261206**、**pmv3d_cavity_pilot_20261206**、**pmv3d_openpec_pilot_20261206**。已运行二维有限体积、三维腔体留出端口及开域／单 PEC 面消融，腔体网格精度门槛未过。 [理论](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_vector_20261206/) · [全波先导](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_vector_20261206/pilot.html) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_vector_20261206/handoff.html)




<!-- PORT_MAXWELL_INVERSE_20261206 -->
## Port–Maxwell 前端、标定与求解器配对

查找 `python3 research/experiment_handbook/lookup.py port_maxwell_inversion_bench_20261206 --list-views`。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_inversion_bench_20261206/) · [逐物体结果](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_inversion_bench_20261206/per-object.html) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_inversion_bench_20261206/handoff.html)

<!-- PORT_MAXWELL_LOADED_PARITY_20261206 -->

## 跨极化负载的单端口材料判别

查询 **pmv2d_loaded_parity_20261206** 与 **pmv3d_loaded_parity_20261206**。三次接地和一次混合桥在未知同次标量馈路下辨别镜像两支。单桥全扫存在严格无源歧义。附新 TE 缩尺、三维单 PEC 独立加载和细网反馈消融。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_loaded_parity_20261206/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_loaded_parity_20261206/handoff.html)

<!-- PORT_MAXWELL_BRIDGE_GRAPH_20261207 -->

## 多极化桥图与未知支撑盲反演协议 {#port-maxwell-bridge-graph}

跨极化标准的稳定子、长线条数受限的精确平方割、线性时间符号同步和开关寄生重放。附双留出及末两级细网审计的 TE／3D 单 PEC 面前瞻协议。 [定理和复算](../port_maxwell_bridge_graph_20261207/index.html) · [协议](../port_maxwell_bridge_graph_20261207/protocol.html) · [交接](../port_maxwell_bridge_graph_20261207/handoff.html)

<!-- PORT_MAXWELL_IN_SITU_20261207 -->

## 矢量 Port–Maxwell 目标在位可辨识性

证明深位串联的端口子空间充要条件。给出目标在位图表、串联最优尺度、同开补偿并联的局部噪声界与复波切线。已执行端口矩阵核对。二维六件、三维八件全波检验已预注册。
[理论与复算](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_in_situ_20261207/) · [算法](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_in_situ_20261207/algorithm.html) · [实验规程](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_in_situ_20261207/design.html)

<!-- INTERFACE_OED_20261207 -->

## TE 界面共享迹和 Port–Maxwell 的条件采集设计

在已曝光锐边 TE 原始 FVM 波上，固定 32² 母网的新共享界面迹将双留出清洁偏差降 11.17 倍。同网格三维 Mie 强球仍高于 20σ。支路开发件公布 7³ 和 16³ 联合五锚奇异谱及最少新增有效实方向。本轮复用现有观测，未增加盲母体。

[主报告](../interface_oed_20261207/index.html) · [盲测协议](../interface_oed_20261207/protocol.html) · [复现](../interface_oed_20261207/handoff.html)

<!-- MAXWELL_INTERFACE_RANK_20261208 -->

## 粗网共享传输迹与可分辨反演维数

在两颗已曝光强球上，固定母网 Q2 几何与共享 E/H 迹共同通过 2σ。正演机制、两种独立盲合同、逐物体复波和总费用一同交付。

[主报告](../maxwell_interface_rank_20261208/index.html) · [定理](../maxwell_interface_rank_20261208/theory.html) · [复现](../maxwell_interface_rank_20261208/reproduce.html)

<!-- PORT_MAXWELL_WIDEBAND_BLIND_20261208 -->

## 宽带复色散极化图与单 PEC 强反馈

查找 pmwb_te6g_exposed_20261208 和 pmwb_pec_strong_control_20261208。宽带端口在两个已曝光材料上见到不同的隔离底线，四电端口原生复波强正控通过双网格。盲反演的实际评分继续追踪。 [报告](../port_maxwell_wideband_blind_20261208/index.html) · [复算](../port_maxwell_wideband_blind_20261208/handoff.html)

<!-- PORT_MAXWELL_ADAPTIVE_20261208 -->

## 目标在位的无源自适应补偿与跨网格成像

登记号 **pmad08_te**、**pmad08_vector**。包括封存仪器与材料数据、两个独立空间离散、两步等采集比较、原波噪声与材料误差的反例。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_adaptive_20261208/) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_adaptive_20261208/reproduce.html) · [原始波与代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-adaptive-20261208)

<!-- NONSPHERICAL_TRACE_20261208 -->

## 三维非球介质壳的厚度辨识

在同预算下比较重复、升频与斜角，并以独立全波验证壁厚与材料的分辨率。六件参考合格非球盲体、同物体对照及故障账本。

[主报告](../nonspherical_trace_20261208/index.html) · [逐体结果](../nonspherical_trace_20261208/tables.html) · [复现](../nonspherical_trace_20261208/reproduce.html)


<!-- PAPER2_UNIFIED_BENCHMARK_20261208 -->
## 3D Maxwell 强散射统一盲测

同一物理合同比较 T4 状态求解、Fresnel 暗室原波和双留出薄壳。 [研究报告](../paper2_unified_benchmark_20261208/index.html) · [英文图注](../paper2_unified_benchmark_20261208/FIGURE_CAPTIONS.md) · [数据与复算](../paper2_unified_benchmark_20261208/handoff.html)


<!-- PAPER1_UNIFIED_PORT_MAXWELL_20261208 -->

## 多端口校准与全矢量反演的配对对照

在同一批母材料上比较三种射频工况，复用独立验证的二维 TE、单 PEC 三维及两类二维 TM。逐件保存材料、未见端口、新频率以及实测计算时间。

[报告](../paper1_unified_benchmark_20261208/index.html) · [结果](../paper1_unified_benchmark_20261208/results.html) · [复算](../paper1_unified_benchmark_20261208/handoff.html) · [源码与原始结果](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper1-unified-benchmark-20261208)


<!-- transient_growth_tm_20261209 -->
## 二维 Austria 的瞬态增益诊断

用 `python3 research/experiment_handbook/lookup.py transient_growth_tm_20261209 --list-views` 查找 30 个配对输入。固定数据的单次电流注入、同噪声重复强迫与全波静态切线分别复算。 [报告](../transient_growth_tm_20261209/index.html) · [复现](../transient_growth_tm_20261209/REPRODUCE.md)


<!-- PORT_MAXWELL_PARASITIC_CEILING_20261209 -->

## 腔内可切换寄生端口与少端口材料秩

查询 `pmpc09_te` 和 `pmpc09_3d` 的完整观测 ID。两套全波模型各有六个独立对象，双留出、新端口、等采时、两阶段 Virtual VNA、材料奇异谱及器件损耗全部归档。 [报告](../port_maxwell_parasitic_ceiling_break_20261209/index.html) · [交接](../port_maxwell_parasitic_ceiling_break_20261209/handoff.html)


<!-- PM_PRSOM_MATERIAL_SUBSPACE_20261209 -->
## 端口约化电流与互易材料空间

查找 `pmprsom_tm_20261209`、`pmprsom_te_20261209`、`pmprsom_pec_20261209`。21 件已封存材料复用原单频带噪波，对照 PR-SOM、端口 Woodbury、Takagi 与四种旧后端。保存双留出、投影电流和单线程成本。

[报告](../port_maxwell_prsom_material_subspace_20261209/index.html) · [复现](../port_maxwell_prsom_material_subspace_20261209/handoff.html)


## 2／4 端口 Port–Maxwell VNA 首件设计

查询 `pmhw09_n2`、`pmhw09_n4` 的完整观测 ID。带寄生复波、桥环、独立 p 注入、三种弯缆对照、两/三臂及 50 次切换重放全部为合成证据。另有 BOM、VNA 试验 SOP 和独立实物全波待验合同。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_hardware_bench_20261209/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_hardware_bench_20261209/handoff.html)


<!-- PORT_MAXWELL_REGIME3_DISPERSIVE_CLOSURE_20261209 -->
## Regime III 宽带校准和 PCB—3D 容差

查询 **pmr3c09_n2**、**pmr3c09_n4**、**pmr3c09_3d** 的完整观测 ID。三臂低采时、同面尾部等观测反例和静态匹配券／实际工作点的配对成像证据。 [报告](../port_maxwell_regime3_dispersive_closure_20261209/index.html) · [交接](../port_maxwell_regime3_dispersive_closure_20261209/handoff.html)


<!-- PORT_MAXWELL_HIGHQ_PARASITIC_20261209 -->

## 三态寄生端口的耦合与硬件门槛

查询以 `pm_highq_parasitic_20261209` 开头的数据族及各物体完整 ID。 [报告](../port_maxwell_highq_parasitic_20261209/index.html) · [复现](../port_maxwell_highq_parasitic_20261209/handoff.html)


<!-- PORT_MAXWELL_UNIFIED_SOLVER_MVP_20261209 -->
## Port–Maxwell 统一求解与双支柱首件

同一原始波重放松／紧 Jacobi 与 Woodbury，保留已付 12/20 秒端点。另附三种原厂开关、同六件单 PEC 母体的寄生墙重放和二口校准券。

[报告](../port_maxwell_unified_solver_mvp_20261209/index.html) · [复现](../port_maxwell_unified_solver_mvp_20261209/handoff.html) · [跨实验总账](../port_maxwell_unified_solver_mvp_20261209/ledger.html)


<!-- PORT_MAXWELL_SENSITIVITY_AND_NULLSPACE_20261210 -->

## 三态寄生开关相位公差与单频材料零空间

查询 pmsens10_closed75、pmsens10_near75、pmsens10_near80、pmjac10_216。 [报告](../port_maxwell_sensitivity_and_nullspace_20261210/index.html) · [逐件数据和复现](../port_maxwell_sensitivity_and_nullspace_20261210/handoff.html)


<!-- PORT_MAXWELL_VVNA_STRONG_CONTROLS_20261210 -->

## 无源 Virtual VNA 的强两阶段对照

复用 pm_highq_parasitic_20261209_closed_modal 和 pm_highq_parasitic_20261209_near 的 4 主动口、20 码观测。 [报告](../port_maxwell_vvna_strong_controls_20261210/index.html) · [复算](../port_maxwell_vvna_strong_controls_20261210/handoff.html)

<!-- PM_HIGHRES_3D_20261211 -->

## 多频 16 端口三维高分辨率比较

`pm_highres3d_20261211` 用六件独立材料比较固定四口、两条 Virtual VNA、原波直接法和理想全阵。[三维报告](../port_maxwell_highres_3d_benchmark_20261211/index.html) · [数据与复算](../port_maxwell_highres_3d_benchmark_20261211/handoff.html)


<!-- PM_P2_SPECTRAL_20261212 -->
## 端口加载与固定点收敛

用 pm_p2_3d_20261212 查八件三维材料，pm_p2_modal_20261212 查亮暗模。复用 fresnel3d_iop2009_pp13_tp5_20261208 的 TwoCubes 与 CubeSpheres 官方处理版。 [研究报告](../pm_ext_p2_fixedpoint_spectral_20261212/index.html) · [证明](../pm_ext_p2_fixedpoint_spectral_20261212/theory.html) · [复算](../pm_ext_p2_fixedpoint_spectral_20261212/handoff.html)


<!-- PM_P1_PFSOM_20261212 -->

## P1　开关寄生口与共同电流反演

六件多频、六件开闭腔和两件 Fresnel 实物。依次查找 pm_highres3d_20261211、pmjac10_216、fresnel3d_iop2009_pp13_tp5_20261208 和补充角度视图 pfsom_fresnel_angles_20261212。[中文报告](../pm_ext_p1_pfsom_20261212/index.html) · [理论](../pm_ext_p1_pfsom_20261212/theory.html) · [复算](../pm_ext_p1_pfsom_20261212/handoff.html)

<!-- PM_P5_PHYSICS_20261212 -->

## 三维物理展开、校准不变性与零样本去噪

查询 pm_p5_random3d_20261212 与 pm_p5_feed_20261212。六件开域合成、另一组闭腔及两件实物逐件配对，训练与测试隔离。 [主报告](../pm_ext_p5_physics_learning_20261212/index.html) · [复现](../pm_ext_p5_physics_learning_20261212/handoff.html)


<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->
## 级联误差、网格近似与稳健保真项

查询 p4prior12、p4a_70、p4b_75、p4c_codes、p4c_freq。12 件独立先验用于训练，三组母对象各六件，码域沿用 A。[研究报告](../pm_ext_p4_noise_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_noise_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_noise_norm_bae_20261212/handoff.html)


<!-- PM_P8_CAUSAL_20261212 -->
## 宽带正实校准与三维 Debye 反演

查 pm_p8_rational_20261212 和 pm_p8_debye_20261212。12 件原波及三次额外噪声，四件细网色散体模，双留出计分。 [中文报告](../pm_ext_p8_causal_loewner_debye_20261212/index.html) · [三场切片](../pm_ext_p8_causal_loewner_debye_20261212/viewer.html) · [复算](../pm_ext_p8_causal_loewner_debye_20261212/handoff.html)

<!-- PM_P3_MANIFOLD_20261212 -->

## 低频材料预测能否识别高频隐藏端符号

查 pm_p3_rf_20261212、pm_p3_sign_20261212、pm_p3_joint_20261212。已曝光空心体只改高频一处方向并同步权重，材料 Rel-L2 从 0.900 降到 0.384。 [主报告](../pm_ext_p3_manifold_riemannian_20261212/index.html) · [校准](../pm_ext_p3_manifold_riemannian_20261212/calibration/index.html) · [复现](../pm_ext_p3_manifold_riemannian_20261212/handoff.html)


<!-- PM_P6_RWG_20261212 -->

## P6　加载特征模与近场材料可辨性

查 pm_p6_rwg_20261212 的 96 个视图。六件已曝光材料、五套装置及加密参考。偏心球复用 pdni_mie3_20261206 的十二件。[中文报告](../pm_ext_p6_mom_tcm_vsie_20261212/index.html) · [交互谱](../pm_ext_p6_mom_tcm_vsie_20261212/explore.html) · [复现](../pm_ext_p6_mom_tcm_vsie_20261212/handoff.html)


<!-- PM_P7_CLOSED_LOOP_20261212 -->
## 闭环开关码、积分时间与三维材料误差

查询 pm_p7_open_20261212 和 pm_p7_cavity_20261212。两组各六件独立材料，比较静态码与依反馈选择的 12、16、24 码。 [报告](../pm_ext_p7_adaptive_codebook_20261212/index.html) · [三维查看器](../pm_ext_p7_adaptive_codebook_20261212/viewer.html) · [复算](../pm_ext_p7_adaptive_codebook_20261212/handoff.html)

<!-- PM_P3_V2_SIEGEL_20261212 -->

## 什么时候能证明隐藏端的符号选对了？

P3V2CAV8 八件闭腔，pm_p3v2_edge_20261212 近边界与实测腔，pm_p3v2_rf64_20261212 的断桥，pm_p3v2_transfer_20261212 历史六件。 [报告](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/index.html) · [切片](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/atlas.html) · [交接](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/handoff.html)


<!-- PM_P6V2_TCM_20261212 -->

## P6-v2　有限带调位与未测波预测

查 pm_p6v2_tcm_20261212、pm_p6v2_star_20261212。共 930 条观测视图。旧材料六件，独立曲面六件，分支分别判读。[主报告](../pm_ext_p6_v2_mom_tcm_codesign_20261212/index.html) · [切片与复波](../pm_ext_p6_v2_mom_tcm_codesign_20261212/explore.html) · [交接](../pm_ext_p6_v2_mom_tcm_codesign_20261212/handoff.html)


<!-- PM_P4_ADAPTIVE_V2_20261212 -->
## 端口波中的子网格误差、共享相漂与错档识别

查 p4v2_field、p4v2_contact、p4v2_delay、p4v2_sweep、p4v2_thermal、p4v2_transfer、p4v2_four。前两组同六件。旧材料、负载和新热噪控制分开计数。[报告](../pm_ext_p4_v2_adaptive_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_v2_adaptive_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_v2_adaptive_norm_bae_20261212/handoff.html)


<!-- PM_P2_V2_20261212 -->
## 高对比三维与端口耗散 P2-v2

开放域用 pm_p2_v2_3d_20261212，Q=500 闭腔用 pm_p2_v2_pec500_20261212。每件有独立的训练、探针和带外 ID。随机两组各 18 件分列。实测沿用 fresnel3d_iop2009_pp13_tp5_20261208。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/index.html) · [证明](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/theory.html) · [复算](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/handoff.html)


<!-- PM_P8_V2_CAUSAL_20261212 -->
## P8-v2　宽带极点辨别与三维组织色散

查 p8v2_a_20261212、p8v2_b_20261212。22 件负载与另 8 件的格间极点和故障，8 件体模的色散、网格与定量分离。 [中文报告](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/index.html) · [交互剖面](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/viewer.html) · [复算](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_CROSS_GRID_20261212 -->

## 跨网端口学习与独立坐标场

查询 pm_p5v2_independent_24_20261212。独立训练、验证和压力样本与已曝光的开域、闭腔和实物分开记账。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/index.html) · [复现](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/handoff.html)


<!-- PM_P7_V2_REALTIME_20261212 -->
## 实时闭环选码、局域信息与三维成像

按 pm_p7v2_open_20261212、pm_p7v2_sparse_open_20261212、pm_p7v2_sparse_pec_20261212 和 pm_p7v2_walsh_20261212 查询。六件经典体、六件新偏心体、十件新高 Q 闭腔材料及一个解析正例分开统计。 [中文报告](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/index.html) · [时延曲线](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/phase.html) · [三维材料](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/viewer.html) · [复算](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/handoff.html)


<!-- PM_P2_V2_RESONANCE_20261212 -->
## 114 模闭腔的盲测与端口可见性

用 pm_p2_v2_resonance_20261212 复算 114 模强散射的联合门。三批不要混池，固定几何有曝光史。开域和 Fresnel 沿用旧观测，同一物体跨轮不增加独立样本。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/index.html) · [定理](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/theory.html) · [切片](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/viewer.html)

<!-- PM_P5V2_SUBCELL_20261212 -->

## 子体素学习和独立确认

预注册确认组 pm_p5v2_confirmation_20261212 六件与已曝光六件分开。闭腔开发组 pm_p5v2_pec_detail_dev_20261212 仅用于先验和均值更新选择。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/handoff.html)


<!-- PM_P1V2_20261212 -->

## P1-v2　端口能分辨什么材料界面

复用 pmjac10_216、pm_highres3d_20261211、P2-v2 高对比三族、Fresnel 固定天线与角度留出。[报告](../pm_ext_p1_v2_pfsom_breakthrough_20261212/index.html) · [推导与界限](../pm_ext_p1_v2_pfsom_breakthrough_20261212/theory.html) · [复现](../pm_ext_p1_v2_pfsom_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_NATIVE_20261212 -->

## 全域细网材料与端口可辨识性

pm_p5v2_offset_panel_20261212 六件首次检验，原高分组与此前确认组仅作复演。独立计数按材料，70 与 80 dB 属于配对条件。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/handoff.html)

<!-- PM_P5V2_VISIBLE_PRIOR_20261212 -->

## 材料退化、开关公差和实物计时

pm_p5v2_shift_panel_20261212 和 pm_p5_v2_closed_contrast_confirmation_20261212 各六件，另有三个已曝光开域组与一个母闭腔组。实物两实例仍为两件，重复计时不能增加样本数。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/handoff.html)

<!-- PM_P5V2_LOCALFIELD_20261213 -->

## 局域场与细节可辨性

pm_p5v2_seam_panel_20261213 及 pm_p5_v2_closed_localfield_confirmation_20261213 各新增六件。开域每件的气隙或夹层另有一套替代态，不作为额外样本。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/handoff.html)

<!-- PM_P5V2_TRAJECTORY_20261213 -->

## 反演轨迹与体素内细节

pm_p5v2_contrast_panel_20261213 及 pm_p5_v2_closed_trajectory_confirmation_20261213 各新增六件。开域分别三件含大腔、三件含强夹杂，每件跨两档噪声配对，闭腔每件配对五臂。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/handoff.html)

<!-- PM_P5V2_MOMENTS_20261213 -->

## 体素内可辨性与复波外推

pm_p5v2_moment_panel_20261213 及 pm_p5_v2_closed_moments_confirmation_20261213 各新增六件。开域分别三件异形内腔、三件不同厚度高核，每件跨两档噪声配对，闭腔每件配对四臂。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/handoff.html)

<!-- PM_P5V2_TRANSFER_20261213 -->

## 跨频训练与零样本相干导数

pm_p5v2_transfer_panel_20261213 和 pm_p5_v2_closed_transfer_confirmation_20261213 各新增六件。开域三件分支或折弯腔及三件复合高核，各有两档噪声。闭腔每件有五种配对方法。均已曝光。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/handoff.html)

<!-- TMTT_ACTIVE_20261213 -->

## 不断开待测网络时，哪些误差仍能校准？

Pillar 1 新 12 件网表、历史六类跳相错频、公开实测 DUT 的数值级联与 16/64 口阵列。检索 tmtt_active_。 [主文](../tmtt_active_calibration_flagship_20261213/index.html) · [理论](../tmtt_active_calibration_flagship_20261213/theory.html) · [复算](../tmtt_active_calibration_flagship_20261213/handoff.html)


<!-- PILLAR3_PEC_20261213 -->
## 全波金属腔的端口阻尼与体素恢复

p3pec13_fullwave_20261213 提供 12 件全波闭腔自由体素、4 件相图和单列开发数据。Q、SNR 与时隙是件内条件。 [论文](../tap_highq_port_damping_flagship_20261213/index.html) · [证明](../tap_highq_port_damping_flagship_20261213/theory.html) · [数据](../tap_highq_port_damping_flagship_20261213/handoff.html)


<!-- TAP_TCM_20261213 -->

## Pillar 2　静态天线几何与可检材料秩

查 tap_tcm_ 前缀及 20261213 后缀。四组材料分列，498 条观测视图。[主文](../tap_tcm_hardware_codesign_flagship_20261213/index.html) · [切片](../tap_tcm_hardware_codesign_flagship_20261213/explore.html) · [复现](../tap_tcm_hardware_codesign_flagship_20261213/handoff.html)


<!-- PAPER_C_INTERVENTIONS_20261215 -->
## Paper C · 保持连接的最少校准干预

从 paper_c_rf_20261215、paper_c_loss_20261215、paper_c_switch_20261215、paper_c_em3d_20261215 和 paper_c_hybrid_20261215 查原始读数。 [研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/handoff.html)


<!-- PAPER_B_PLTCM_20261213 -->

## Paper B　静态天线、可检秩与加工误差

五个数据族共 778 条视图。沿用原 16 件公开材料，另有 17 对构造，不累加重复条件。 [主文](../paper_b_pltcm_robust_design_20261213/index.html) · [逐件体视图](../paper_b_pltcm_robust_design_20261213/explore.html) · [复现](../paper_b_pltcm_robust_design_20261213/handoff.html)

<!-- VPD_PAPER_A_EVIDENCE -->
## Paper A · 虚拟端口阻尼与频序对照

旧主组和 320 条件按原 ID 重放。新三带是 8 件材料的配对。双球 289 个初值只算一件。 [报告](../tap_highq_port_damping_flagship_20261213/vpd_evidence/index.html) · [复算](../tap_highq_port_damping_flagship_20261213/vpd_evidence/handoff.html)


<!-- PaperB_observability_20261216 -->
## Paper B　边元复核与十件盲测

新材料和装配各十个，另列已知球与空场的独立三维求解。 [研究结果](../paper_b_observability_p0p1_validation_20261216/index.html) · [复现](../paper_b_observability_p0p1_validation_20261216/handoff.html)

<!-- PAPER_A_P0P1_20261216 -->
## Paper A　跨求解器、非理想仪器和跨腔复核

用 vpd16_yee_20261216、vpd16_device_20261216 和 vpd16_box_20261216 查询 18 件材料的 840 个视图。60 与 80 格、原腔与长腔、原始与扣空均为件内条件。 [报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_a_vpd_p0p1_validation_20261216/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_a_vpd_p0p1_validation_20261216/handoff.html) · [原波与模型](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-a-vpd-p0p1-20261216)


<!-- PaperB_absolute_20261216 -->
## Paper B　严格双回波下的全码秩

已曝光的空腔与标定球。最细增强边元消元后 S2 实得 61，S1 全码至多 51。 [研究结果](../paper_b_absolute_spectrum_20261216/index.html) · [复现](../paper_b_absolute_spectrum_20261216/handoff.html)


<!-- abc_mechanism_20261216 -->
## 三篇论文的配对复核

同向初梯度仍可给出不同更新。S2 在八个扫点超过全码界。标准容差和验证频率限制四态可靠性与旁路判断。 [研究结果](../abc_mechanism_audit_20261216/index.html) · [复现](../abc_mechanism_audit_20261216/handoff.html)
