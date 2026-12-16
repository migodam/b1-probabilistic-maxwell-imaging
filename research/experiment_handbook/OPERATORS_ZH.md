# 复用哪个算子，放到哪台机器

**先选与材料、端口和边界一致的 forward，再选执行设备。** 查询命令同时给出实际函数、设备、工作区源码和计费边界。完整清单有 26 个入口；表中的 CPU/GPU 表示已有实现适用的位置。[算子登记表](OPERATORS.csv)

```bash
python3 research/experiment_handbook/lookup.py --operator list
python3 research/experiment_handbook/lookup.py --operator paper_cie_fft
python3 research/experiment_handbook/lookup.py --operator srap_vector_ap
```

|物理或干预|已有入口和用法|比较容易出错的地方|
|---|---|---|
|24² scalar-TM 密集 VIE，原物理目标、梯度、corrector|CPU `tm_dense`、`physical_corrector`；已有同类 CUDA `tm_cuda` 的 `SharedOperators` 和 `ObjectiveLane`。混合 TRF/SVD 有 `trf_hybrid`|共享 G 与背景，一个独立材料对应自己的场和分解。分解、forward/adjoint RHS、候选的原物理审计，以及候选被拒绝的代价都要计|
|FFT-TSOM、DPCS/APCS 与 CIE|小网格 `tsom_native` 或已实现的 `tsom_cuda`；文献 Austria 用 `paper_2d_forward` 的 `acquisition/fft_forward/make_model` 及 `paper_nie`、`paper_cie_fft`|冻结数据确定性电流、Fourier 模式和增长、sourcewise/global PR、β、归一化和停止量。确定性电流被锁定与仅截 Fourier 空间是两种限制|
|A+、G19、R14 双度量| `aplus` 是四格不重叠局部 Green 块、实盒条件读出；`g19` 用 `LowRankDenominator`；`stateful_dualmetric` 保存 PR 历史、阶段和辅助状态|记录实际构造基的内部 G 或观测 S、是否计入材料相关度量导数。current/material 两块度量、MM/Arc、current 初值各自可能改变轨迹|
|R12 AP/DR、R13 事件| `dr_ap` 的 `DenseFieldCurrentProjectors` 与 `run_projection`；阈值和起跳用 `material_events`|DR/AP 用相同的物理双场和共享材料读出；预分解、投影 RHS、AP 准备、反射或加速、原物理验收都收费|
|SRAP 二维半环、直线与 Fresnel| `srap_2d` 的 `route_basis/BallProjector/run_cie_arm`；实测 `measured_ports` 的空场拟合和每源接收算子|同端口数还要核对坐标、波型、缺失通道、掩码和 adjoint。跨源共用或逐源噪声球跟随具体程序。60² 时区分建立投影的费用、实际投影次数和到达阶段|
|固定 Green 的多源材料峰值证书| `z_alg_sector_inertia` 用 `prove` 认证矩阵负特征值数和源空间谱界，并以 `certify_dark_obstruction` 核对严格暗向量|共享材料把标量不等式推广到照明组合。若二次型有 ν 个负方向，界只去掉至多 ν 个源方向；同网格与正定版本比较。旧环上限 5 时，逐源计算失去此界，12 源联合仍严格排除。[推导和复算](../z_alg_secant_tasks/multiple-illuminations.html)|
|固定 Green 的端口对称性与逐组发射| `z_alg_orbit_exclusion` 核对收发闭合并回放区间判据；`z_alg_exposure_prefix` 以实际发射器为单位回放停止规则|按保存阵列的坐标和相位确定源组；使用预设误差上限，同时保留超合同发射费用及事后固定前缀对照。[复算入口](https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/z_alg_secant_tasks/highdim/reflection/README_ZH.md)|
|三维 Maxwell|R1 `tensor_dda` 检查小型各向异性、横向极化与 Mie。R8 `vector_paper` 用三维 Fourier PR。SRAP `srap_vector` 的 dyadic FFT 前向与伴随用逐源 BiCGSTAB，`srap_vector_ap` 的端口投影用 CG|R1 张量自由度与 SRAP 标量 χ 乘三分量场不同。SRAP 三维观测的所有源共用一个 Frobenius 噪声球。分清发/收位置、极化通道与材料数，记录 GPU 显存、谱基、原方程残差及物理误差|
|NN 初值与 A17 投影交换|R8 `nn_features` 配 `nn_material`；A17 修复版 `a17_projected` 配同秩基和等时全梯度|NN 材料要按求解器建立合法状态。把同一初值同时给 direct、AP/DR 和 CIE 并记录转换损失。A17 须比较实际盒投影后可行收益和终点材料|
|二维固定损耗 TM 与接收椭球|CPU/Arb 的 zalg_unified_lossy_receiver 提供原正演球、公共耗散 Gram 及逐读数接收端区间。|确认耗散比来自相同材料合同。共同标量与各源独立乘子的比较须共用物理信息和半径，公共解的费用另列。|

### 怎样在已有队列上运行

先查完整观测并恢复原数据。下面是对现有二维程序的调用示例，使用新指定的结果目录。这里的输出保存到已挂载外置工作区的本轮目录。阅读历史结果可直接使用只读复算器。[逐步实例](WALKTHROUGHS_ZH.md) · [SRAP 的原始复现和物理依赖](https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/srap_cie_array_study_20261121/REPRODUCE.md)

```bash
python3 research/experiment_handbook/lookup.py srap_main24 --list-views
# 在具备原研究物理依赖的 Inv_SLAM 环境中执行。
SRAP_OUTPUT="$PWD/.artifacts/my_paired_run/predictions" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
Gaussian/.venv_nn/bin/python research/srap_cie_array_study_20261121/run_study.py \
  --cohort confirmation --ids s2d_010__pw180_10x20 --arms dual,srap --workers 1
```

### Mac mini、i9 与 RTX 4060

|工作|设备选择及原因|发布时写什么|
|---|---|---|
|读冻结数组、逐对象评分、作图、小尺寸机制干预|Mac mini M4 可立即完成，也适合做单线程配对。已有计时争议先用保存状态重放|实际 BLAS 线程、wall/CPU，是否调用了新物理求解。按磁盘读取计费时和迭代 body 计时区分|
|多对象的独立 CPU 反演|XINAN i9-14900HX 有 24 核/32 线程。可同时利用 P 核、E 核及 SMT 提高总吞吐。等墙钟的同一个对象，各方法给相同核心类别、线程和可比负载；分批并轮转方法顺序|记录每对象完成的阶段、原物理审计次数、单臂 CPU/wall 与整批历时。避免把异构并发的超时分配当成物理优势|
|重复的 576 维 dense LU/adjoint、三维 dyadic FFT、已有批求解或训练|远端 RTX 4060 的已有 CUDA 实现优先。先检查占用、可用显存和所需精度。一次小作业若传输和建图时间占主导，可继续用 CPU|记录 device、实际 dtype、同步后的 GPU/wall、显存峰值、传输、预计算和摊销对象数；单列冷启动与共享热缓存|
|对设备表现有冲突|同一公开算子、同一对象、同一调度先看完成工作量。旧 U11 在两机甚至运行了不同秩和阶段；修正版本历史上，两机采样的单线程审计/FFT 用时仍差 2.18–2.39 倍|如需要解释 i9 的 1.6 GHz，读活跃核心有效频率、封装功率、供电/温度限制与实际耗时。全核页的平均时钟不能解释单线程排名；本手册没有更改系统功耗设置|

[旧 U11 机器与版本对照](https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/srap_cie_array_study_20261121/engine_dev/HARDWARE.md) · [源代码与停机量勘误](BASELINES_AND_ERRATA_ZH.md)

遇到新物理类别时，先用现有参照验证最可能改变结论的环节。二维近场的源依赖 mask 不可交给任意矩形 Y 的“全端口”模型。三维可复用球的 Mie 或一次有必要的细化检查；已有鉴定只覆盖原网格、电尺寸、材料和误差预算。没有任务相关差异时，直接复用现有回执。

### 有限孔径的整类材料假设

[带边矩阵阈值测试与原生传播复用](../z_alg_optical_inertia/ip_guided_v4/REPRODUCE.md)提供源和接收矩阵的同合同接口，支持非均匀空间实区间、已知损耗角、独立正演见证。每份读数的在线时间与必要的阵列及物理区间复算时间单列。

## 感应电流网络的独立端口验收

同一 96 件材料和 22 条 Fresnel 观测上的电流域训练、两条长物理基线、实际重复墙钟与新增双网格对照。 [Track C 实验与复现](../hc_cie_large_scale_20261130/track_C/)

<!-- VA_CIE_PART1_20261201 -->
Part 1 复用原 CUDA FFT-TSOM 更新，只对内部圆盘 Green 核引入复波数并退火。软可见通过扩展原坐标、保留同一逐源 PR 对照。全原频候选、电流、墙钟和复核入口已登记。 [Part 1 报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/)

### Track 3 有限孔核原端口更新

状态电流的稀疏更新和有限块端口损失由原 TM 传播复算。原频审计对各方法共用。保留成本和排序反转实例。 [第三线报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/carve_isp_20261201/track3_flow_topological_carving/)

<!-- MIMO_INVFREE_CIE_20261201 -->

## 无逆消元与原始功率波拟合

新增 96² 方脉冲正演、32² 共用全波电流后端、相关 GLS 与原始波局部阻抗剖面。固定负载 FFT-TSOM 使用旧 R8 电流更新及本轮有效传播。各方法计相同墙钟。 [实现与复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/reproduce.html)

<!-- tm_scattering_pathology_20261202 -->
## 强弱共存的二维 TM 病理诊断

本轮从 96² 方脉冲细网生成独立复场，32² 圆盘算子重解保存材料、精确切线与伴随。在线经典基线保留每步材料及 1、10、50、200 步的同步辅助电流，离线重解和固定 CIE 电流空间剖面另计。 [实现合同](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/methods.html) · [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/reproduce.html)

<!-- LOSS_DISPERSION_20261202 -->

## 多频导电和单极 Debye 的二维全波反演

`ld26_tm_fdfd` 提供复伸缩 PML、区域外精确消元、原频端口和精确切线。`ld26_debye_dbim` 用共同物理盒做逐频、跳频、联合反演。条件灵敏度和网格取证分开记录。 [实现与复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/multifrequency_loss_dispersion_20261202/reproduce.html)

<!-- BASE_POLARIZATION_TMTE5_20261202 -->

## 二维形状与极化配对

`bp2_independent_fvm` 用标量 Ez／守恒 Hz 取得参考复场。 `bp2_independent_tangent` 在同物理材料上给出独立细网谱。 `bp2_coarse_em` 执行方格胞心 VIE 或共享法向 D 的 RT0。 `bp2_classics` 以同一观测运行机制基线。[算子与对照](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/base_polarization_20261202/)

<!-- TM_INFORMATION_BOUNDARY_20261202 -->

## 电尺寸相界的校正方脉冲正演

`tm_boundary_deconvolved_20261202` 提供既有方脉冲经对称低频反卷积后的标量 TM 核。`tm_boundary_regional_jac_20261202` 以细网实际总场计算真值处区域奇异谱。`tm_boundary_relay_dbim_20261202` 使用同频原场控制迭代、继承和终选。[代码和复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/reproduce.html)

<!-- SELECTIVE_VIRTUAL_LOSS_20261202 -->

## 材料选择性虚损的二维对照

`svl26_stage1_integral` 支持固定空气核的正虚部及全空间复波数。`svl26_stage1_cie_dbim` 保存各档原频审计。 [方法合同](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/selective_virtual_loss_20261202/engine.html)

<!-- SUBCELL_INTERFACE_INVERSION_20261202 -->

## 可微亚像元张量、开放脉冲和独立复测

sci3_tensor_cut 对已知或未知幅值编码做 TM／TE 全波预测。sci3_pulse64_fft 用原方格卷积与实际代数残差测加密像素。sci3_blind_and_replay 保留严格墙钟候选并通过独立细网复场核验。[方法和封存配置](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/subcell_interface_inversion_20261202/operator.html)


<!-- VA_CIE_PART2_20261201 -->
Part 2 登记精确非零支撑的原无损 VIE，支持复波数辅助因子以及任意切向/伴随的全域恢复。 [原报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)

<!-- DIR5_POWER_SWITCH_20261202 -->

## 无相位 TM 和内侧分流恢复

`dir5_phaseless_tm` 走功率目标与材料原频审计。`dir5_shunted_rf` 使用接在未知串联漂移内侧的已知负载。 [预算和适用范围](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir5_phaseless_and_rf_cal/solver.html)

<!-- DIR2_DEBYE_CONFIRM_20261202 -->

## DIR2 的复对称九点、独立造数与谱 DBIM

`dir2_nine_point_tm` 的普通转置利用 A=Aᵀ，与继承的轴向九点物理扩展分别计时。`dir2_fine_volume_tm` 采用复域独立积分；`dir2_spectral_dbim` 提供五频同墙钟路径。 [算子协议](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir2_multifreq_debye_weak_core_20261202/operator.html)

<!-- DIR3_SAMPLING_ROUTED_AP_20261202 -->

## 逐源掩码的采样、标量门与图 AP

`dir3_sampling_native_gate` 与 `dir3_source_grouped_graph_ap` 以未填充的真实拟合端口生成初值和路由。具体更新使用同一实盒、原频全波检查和 Mac 单 BLAS 线程。 [方法与计费](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/methods.html)

<!-- DIR1_BIE_DUALPOL_INTERFACE_20261202 -->

## 二维多区域 Müller 与独立贴合有限元

dir1_bie_muller_tmte 按每个介质区域耦合界面场迹与加权法向导数。dir1_fitted_p3 使用 P3、复坐标外层和独立体积分端口。两个入口均给出双精度核验。[理论](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/theory.html) · [核验](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir1_bie_dualpol_interface/verification.html)

<!-- CAYLEY_FIXEDPOINT_20261202 -->
## 固定背景 Cayley 图投影和谱体检

调用 cayley_fixedpoint_native 获取紧弧和带掩码原频球投影。cayley_fixedpoint_spectrum 分列全谱与角谱有界计算。 [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/reproduce.html)


<!-- VE_HOST_NULLING_20261203 -->
## 训练端口 Rayleigh 消零

ve_host_nulling_train_right_multiply 只对原训练矩阵和合法实测矩形做线性组合。ve_host_nulling_bg_dbim_audit 用完全原始训练端口的状态方程为材料候选付费审计。 [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/ve_host_nulling_20261203/reproduce.html)

<!-- EM_IRWRI_TV_GATE01_20261203 -->
九点 EM IR-WRI 使用 `OpenHelmholtz` 和逐源掩码的接收空间消元。紧域等效边界读取场和法向通量。固定背景空气修正作为单独分支。正演、稀疏 LU、接收投影、凸材料内步及实际原 VIE 验收分别计时。 [实现与结果](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir3_em_irwri_tv/reproduce.html)

<!-- phaseflow_rytov_dbim_20261203 -->

## 原频 VIE 的复相干切线

phaseflow_vie_port_metric 在共享掩码上提供实线性 JVP 和 VJP，原频留出通过付费材料重解。 [数学与复算](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir1_phaseflow_sdri/theory.html)

<!-- LAPLACIAN_SOM_20261203 -->

## 逐源完整残差的 SOM 剖面

共同状态 QR 配逐源接收低秩修正，保留原 CIE 状态 β 乘子及观测硬锁。有限粗细回流与全暗 CGLS 各支付 8 次 D/D*。 [方法与结果](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/laplacian_som_decisive_20261203/)


<!-- transient_growth_tm_20261209 -->
## 逐步记录 TSOM 与 CIE-TSOM 的切线

`transient_growth_tm_20261209_update` 保存实材料、实际 Fourier 系数和 PR 历史。`transient_growth_tm_20261209_diagnostics` 从原轨迹按固定物理尺度注入扰动，分别计更新、自动微分与全波复核。 [运行方法](../transient_growth_tm_20261209/REPRODUCE.md)


<!-- PORT_MAXWELL_PARASITIC_CEILING_20261209 -->

## 体域带载重求解与全端块复用

同一材料比较 TE 守恒有限体积与三维单 PEC 矢量积分的增广带载状态、波域反馈及阻抗 Schur。计实际体域因子、右端、材料导数和同机原波残差。原波 DBIM 与两阶段 Virtual VNA 读取共同合法观测。 [算子与实验](../port_maxwell_parasitic_ceiling_break_20261209/methods.html) · [复现](../port_maxwell_parasitic_ceiling_break_20261209/handoff.html)


## Touchstone 开关板与复端口标定

`pmhw09_nodal_twin` 是含分布线及开关寄生的 2n 端口 Schur 消元。`pmhw09_vna` 从 .s2p/.s4p 到五态辛初始化、GLS、下游 F1−F0、独立真值与无源审核。`pmhw09_field_compare` 评分冻结 q 面留出、噪声掩码和未见复波。 [复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_hardware_bench_20261209/reproduce.html)


<!-- PORT_MAXWELL_HIGHQ_PARASITIC_20261209 -->

## 闭腔高 Q 与近场寄生端口算子

复用三维矩阵的场切线与原波评分。附闭腔模态一致性、逐码体解及阻抗 Schur、等时间链路预算。 [算子](../port_maxwell_highq_parasitic_20261209/geometry.html)


<!-- PORT_MAXWELL_SENSITIVITY_AND_NULLSPACE_20261210 -->

## 开关相位扰动和实材料 Jacobian

用冻结仪表复波重放相位误差，用已保存的材料重算单频切线。 [公式、相位红线和 216 维核分解](../port_maxwell_sensitivity_and_nullspace_20261210/index.html)


<!-- PORT_MAXWELL_VVNA_STRONG_CONTROLS_20261210 -->

## 无源互易网络与局部 Fisher 白化

两阶段加入带解析切线的被动 Cayley、符号锚定、截断和阻尼协方差，使用原 Maxwell 材料盒与双留出。 [推导](../port_maxwell_vvna_strong_controls_20261210/methods.html) · [复算](../port_maxwell_vvna_strong_controls_20261210/handoff.html)

<!-- PM_HIGHRES_3D_20261211 -->

## 开路共享三维矢量态和网络 Fisher

新算子保存 24³→12³ 与 32³→16³ 独立参考和反演、原 VIE 残差、带载网络及两个未拟合复波。逐频网络拟合、材料迭代及留出复验分账。[三维报告](../port_maxwell_highres_3d_benchmark_20261211/index.html) · [数据与复算](../port_maxwell_highres_3d_benchmark_20261211/handoff.html)


<!-- PM_P2_SPECTRAL_20261212 -->
## 端口加载与固定点收敛

pm_p2_cie_dr_20261212 与 pm_p2_fresnel_20261212 将参考加载、有限步内场和原物理审计分开。pm_p2_block3d_20261212 为共享 18 个右端的细网采集。 [研究报告](../pm_ext_p2_fixedpoint_spectral_20261212/index.html) · [证明](../pm_ext_p2_fixedpoint_spectral_20261212/theory.html) · [复算](../pm_ext_p2_fixedpoint_spectral_20261212/handoff.html)


<!-- PM_P1_PFSOM_20261212 -->

## PF-SOM 多码电流坐标

由匹配波共同电流重算加载切线，按实际码和掩码锁定局部谱，余部以本构方程消差。消除主动方向后的条件秩单独报告。查 pfsom_highres_20261212、pfsom_cavity_20261212、pfsom_fresnel_20261212。[中文报告](../pm_ext_p1_pfsom_20261212/index.html) · [理论](../pm_ext_p1_pfsom_20261212/theory.html) · [复算](../pm_ext_p1_pfsom_20261212/handoff.html)

<!-- PM_P5_PHYSICS_20261212 -->

## 三维物理展开、校准不变性与零样本去噪

开路多右端切线接六步物理展开，实测按动态支撑解原 VIE。一般耦合链路的去嵌需要完整矩阵。 [主报告](../pm_ext_p5_physics_learning_20261212/index.html) · [复现](../pm_ext_p5_physics_learning_20261212/handoff.html)


<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->
## 级联误差、网格近似与稳健保真项

p4_bae、p4_switch、p4_code_irls、p4_frequency 分别处理网格误差、级联协方差、偶发错码和频移。p4_cuda 从终点材料以复双精度独立核验三维原方程和两组留出预测。[研究报告](../pm_ext_p4_noise_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_noise_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_noise_norm_bae_20261212/handoff.html)


<!-- PM_P8_CAUSAL_20261212 -->
## 正实共享极点和 Debye 装载切线

查 p8_positive_real_vf_20261212 和 p8_debye_maxwell_20261212。同频同材料复用开路场，实频变化时重解。 [中文报告](../pm_ext_p8_causal_loewner_debye_20261212/index.html) · [三场切片](../pm_ext_p8_causal_loewner_debye_20261212/viewer.html) · [复算](../pm_ext_p8_causal_loewner_debye_20261212/handoff.html)

<!-- PM_P3_MANIFOLD_20261212 -->

## 低频材料预测能否识别高频隐藏端符号

pm_p3_symplectic_20261212 校准，pm_p3_siegel_20261212 拟合，pm_p3_sign_20261212 跨频检验，pm_p3_joint_20261212 联合更新。 [主报告](../pm_ext_p3_manifold_riemannian_20261212/index.html) · [校准](../pm_ext_p3_manifold_riemannian_20261212/calibration/index.html) · [复现](../pm_ext_p3_manifold_riemannian_20261212/handoff.html)


<!-- PM_P6_RWG_20261212 -->

## P6　RWG–VIE、端口特征模和介质球表面双流

三个主入口为 pm_p6_rwg_20261212、pm_p6_vsie_20261212 和 pm_p6_tcm_20261212。金属带用正时谐，旧腔与双流球沿用负时谐。模态正交按总实功率度量，材料谱按成像区同码收发场的非共轭乘积计算。[中文报告](../pm_ext_p6_mom_tcm_vsie_20261212/index.html) · [交互谱](../pm_ext_p6_mom_tcm_vsie_20261212/explore.html) · [复现](../pm_ext_p6_mom_tcm_vsie_20261212/handoff.html)


<!-- PM_P7_CLOSED_LOOP_20261212 -->
## 闭环开关码、积分时间与三维材料误差

pm_p7_dopt 和 pm_p7_cavity 按已采前缀更新设计。pm_p7_fft 复用母 12³ 开路场及同一离散核。 [报告](../pm_ext_p7_adaptive_codebook_20261212/index.html) · [三维查看器](../pm_ext_p7_adaptive_codebook_20261212/viewer.html) · [复算](../pm_ext_p7_adaptive_codebook_20261212/handoff.html)

<!-- PM_P3_V2_SIEGEL_20261212 -->

## 什么时候能证明隐藏端的符号选对了？

查 pm_p3v2_disk、sync、cut、material、bm。四频先导付费，15 组换接可等时替换或另购，双边割线回到原波目标。 [报告](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/index.html) · [切片](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/atlas.html) · [交接](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/handoff.html)


<!-- PM_P6V2_TCM_20261212 -->

## P6-v2　端口加载特征模、预测风险与非球双流

材料谱采用非共轭场积和实轴白化。设计用标定球约束，transfer.py 只用于离线。表面与体素按同一几何库、金属反应和读出比较。[主报告](../pm_ext_p6_v2_mom_tcm_codesign_20261212/index.html) · [切片与复波](../pm_ext_p6_v2_mom_tcm_codesign_20261212/explore.html) · [交接](../pm_ext_p6_v2_mom_tcm_codesign_20261212/handoff.html)


<!-- PM_P4_ADAPTIVE_V2_20261212 -->
## 端口波中的子网格误差、共享相漂与错档识别

p4v2_em 与 p4v2_grid 做全波细分与体积投影，p4v2_resolve 按噪声能量决定是否加密，p4v2_path 追踪留出预测改变。p4v2_mixed 从合法观测调用 p4v2_delay、p4v2_contact 和 p4v2_sweep。[报告](../pm_ext_p4_v2_adaptive_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_v2_adaptive_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_v2_adaptive_norm_bae_20261212/handoff.html)


<!-- PM_P2_V2_20261212 -->
## 高对比三维与端口耗散 P2-v2

端口变换须同时作用于观测与预测。pm_p2_v2_cover_20261212 依赖统一被动参考和端口对共现。反演估计回到原物理波选取。pm_p2_v2_no_load_20261212 可独立检验含混合材料的暗模频带。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/index.html) · [证明](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/theory.html) · [复算](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/handoff.html)


<!-- PM_P8_V2_CAUSAL_20261212 -->
## P8-v2　极点强度、色散切线与子格界面

查 p8v2_pruning、p8v2_chord、p8v2_joint_tv、p8v2_interface、p8v2_ambiguity，均后缀 _20261212。界面法用六频确定共同权重。 [中文报告](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/index.html) · [交互剖面](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/viewer.html) · [复算](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_CROSS_GRID_20261212 -->

## 跨网端口学习与独立坐标场

多尺度立方对称网络与原波审计，体均值守恒的子体素延拓。共享坐标网络在闭腔和暗室逐候选独立拟合。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/index.html) · [复现](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/handoff.html)


<!-- PM_P7_V2_REALTIME_20261212 -->
## 实时闭环选码、局域信息与三维成像

pm_p7v2_native 只接收已放行复波。pm_p7v2_fit 按真实积分计权并另行验证留出预测。pm_p7v2_ternary 只做物理上界。 [中文报告](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/index.html) · [时延曲线](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/phase.html) · [三维材料](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/viewer.html) · [复算](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/handoff.html)


<!-- PM_P2_V2_RESONANCE_20261212 -->
## 114 模闭腔的盲测与端口可见性

114 模材料矩经过有限余弦积分。更换虚拟阻尼能改变非线性轨迹，无法打破模态矩完全相同的材料对。实测以同一物理场复核，开域的独立网与匹配网读出分列。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/index.html) · [定理](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/theory.html) · [切片](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/viewer.html)

<!-- PM_P5V2_SUBCELL_20261212 -->

## 子体素学习和独立确认

在 1,728 个粗格变量上使用守恒映射和 24³ 原波物理切线，单列去除学习残差的同结构对照。高 Q 闭腔用均值约束的细格对偶求解。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/handoff.html)


<!-- PM_P1V2_20261212 -->

## 材料界面与本构可行电流

用两次带约束的最小代价之差估计单格和相邻跳变的分辨率。原 Maxwell 场重算后才可进入候选池。查 pfsom_v2_cavity_20261212、pfsom_v2_ternary_20261212、pfsom_v2_multifreq_20261212 和 pfsom_v2_fresnel_20261212。[报告](../pm_ext_p1_v2_pfsom_breakthrough_20261212/index.html) · [推导与界限](../pm_ext_p1_v2_pfsom_breakthrough_20261212/theory.html) · [复现](../pm_ext_p1_v2_pfsom_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_NATIVE_20261212 -->

## 全域细网材料与端口可辨识性

相同的四频 16 口装置，无论开关码数多少，互易开路量至多有 1,088 个独立实坐标。薄 QR 去掉的是当前切线正交分量。受理与计分必须保留所有原始复读数。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/handoff.html)

<!-- PM_P5V2_VISIBLE_PRIOR_20261212 -->

## 材料退化、开关公差和实物计时

材料训练端的空气场岭算子与在线估计材料的实切线不同。盒投影会重新引入可见误差。保留近端原建议的独立波和最终受理体的波。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/handoff.html)

<!-- PM_P5V2_LOCALFIELD_20261213 -->

## 局域场与细节可辨性

P5 第五轮使用 p=3χ/(3+χ) 作正则坐标。原 χ 盒和原波审核仍适用。公开固定阵列载入和装配、BPS、训练和逐物冷进程分账。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/handoff.html)

<!-- PM_P5V2_TRAJECTORY_20261213 -->

## 反演轨迹与体素内细节

P5-v2 第六轮在训练材料上重放九次原波反演，用极化率受约束试探作为神经修正输入。记录实际训练、状态更新、预测和冷进程。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/handoff.html)

<!-- PM_P5V2_MOMENTS_20261213 -->

## 体素内可辨性与复波外推

P5-v2 第七轮用原始训练波构造四个分阶投影和白化后的分辨率。新增三轴斜率闭腔求解及固定前十矩的实测神经提议。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/handoff.html)

<!-- PM_P5V2_TRANSFER_20261213 -->

## 跨频训练与零样本相干导数

P5-v2 第八轮在带内三个低频和第四频间传递材料误差。闭腔与暗室另检验合法拟合波的非局部导数如何影响零样本坐标场。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/handoff.html)

<!-- TMTT_ACTIVE_20261213 -->

## 不断开待测网络时，哪些误差仍能校准？

tmtt_chart_20261213 提供统一主动校准接口。判明五并联之后是目标 OFF、独立串联还是三臂。保留上游非互易与真实原生双向读数。 [主文](../tmtt_active_calibration_flagship_20261213/index.html) · [理论](../tmtt_active_calibration_flagship_20261213/theory.html) · [复算](../tmtt_active_calibration_flagship_20261213/handoff.html)


<!-- PILLAR3_PEC_20261213 -->
## 全波金属腔的端口阻尼与体素恢复

矩形腔并矢须含纵向场和分布自项。开路电流后匹配生成细网格真值，加载场方程反演。四口逐隙变换与满矩阵拼接后变换分列。 [论文](../tap_highq_port_damping_flagship_20261213/index.html) · [证明](../tap_highq_port_damping_flagship_20261213/theory.html) · [数据](../tap_highq_port_damping_flagship_20261213/handoff.html)


<!-- TAP_TCM_20261213 -->

## Pillar 2　有耗三态、特征模与端口换接

可检秩用指定材料尺度及噪声白化。离散三支路、反馈上界、几何先验及表面复核均有独立入口。[主文](../tap_tcm_hardware_codesign_flagship_20261213/index.html) · [切片](../tap_tcm_hardware_codesign_flagship_20261213/explore.html) · [复现](../tap_tcm_hardware_codesign_flagship_20261213/handoff.html)


<!-- PAPER_C_INTERVENTIONS_20261215 -->
## Paper C · 保持连接的最少校准干预

从 pc15_rfcore、pc15_certificate、pc15_velocity、pc15_access 及 pc15_yee 进入。 [研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/handoff.html)


<!-- PAPER_B_PLTCM_20261213 -->

## Paper B　全码上限与误差切空间

固定设备的装配误差跨频、跨码共享。消去这组未知参数后，原 S1 标定球局部最多 48，原 S2 可达 63。另有离散跨腔与连续调谐证书。 [主文](../paper_b_pltcm_robust_design_20261213/index.html) · [逐件体视图](../paper_b_pltcm_robust_design_20261213/explore.html) · [复现](../paper_b_pltcm_robust_design_20261213/handoff.html)

<!-- VPD_PAPER_A_EVIDENCE -->
## Paper A · 虚拟端口阻尼与频序对照

新增冻结权重、数据选频、腔体子空间场、有限端口方向界和独立 Yee 离散。 [报告](../tap_highq_port_damping_flagship_20261213/vpd_evidence/index.html) · [复算](../tap_highq_port_damping_flagship_20261213/vpd_evidence/handoff.html)


<!-- PaperB_observability_20261216 -->
## Paper B　全码秩与共享装配误差

加密增强边元在校准球消元后，S2 为 67，S1 上限 57。双标定功率单侧压低后为 58。 [研究结果](../paper_b_observability_p0p1_validation_20261216/index.html) · [复现](../paper_b_observability_p0p1_validation_20261216/handoff.html)


<!-- PaperB_absolute_20261216 -->
## Paper B　片反应与全码秩

固定场网格重排面电流剖分，区分近片自反应、外区色散与材料区极化。两项校准功率分别约束。 [研究结果](../paper_b_absolute_spectrum_20261216/index.html) · [复现](../paper_b_absolute_spectrum_20261216/handoff.html)


<!-- abc_mechanism_20261216 -->
## 材料更新、全码上限与校准读数

同点重冻、阈值重放、LC 失配与双面留出噪声检查。仅事后分别比较。 [研究结果](../abc_mechanism_audit_20261216/index.html) · [复现](../abc_mechanism_audit_20261216/handoff.html)
