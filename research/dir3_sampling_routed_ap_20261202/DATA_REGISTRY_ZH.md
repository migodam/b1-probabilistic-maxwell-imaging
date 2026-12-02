# 方向 3 注册与历史暴露

215 条观测的完整 ID、重复材料归组和版本关系见 `data/observations_registry.csv`。`prep_data.py` 由原冻结档案重放这些端口，`audit_data.py` 复核物理编号、相位、互易分组与隔离。公开登记只含 ID、来源、几何和计数。

|本轮条件数|父数据族与完整 ID|历史暴露与统计单位|本地档案及公开说明|
|---:|---|---|---|
|80|`va_cie_part1_fresh20`。`va1_hold_000` 至 `va1_hold_019` 各用 `__half10`、`__full10`、`__full20`，本轮增派生 `__arc12010`。|20 件先前独立生成和评分的材料。四视图配对。|`.artifacts/va_cie_tap_20261201/part1_current_space/inputs/primary` 和本地 `sealed/primary`。[VA Part 1 交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/handoff.html)|
|96|`srap_main24`。`s2d_001` 至 `s2d_024` 各用 `__pw180_10x20`、`__pw120_10x20`、`__ls_line_same_10x20`、`__ls_line_opposite_10x20`。|24 件已评分材料，四种布阵配对。|`research/srap_cie_array_study_20261121/data`。[SRAP 交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/srap_cie_array_study_20261121/handoff.html)|
|9|`la_legacy12`。`la180_austria_rot90_eps3p5`、`la180_austria_rot180_eps3p5`、`la180_austria_rot0_eps4p0`、`la180_double_rings_eps4p0`、`la180_eccentric_shell_eps4p5`、`la180_coupled_triplet_eps4p5`、`la180_kinked_bar_eps4p0`、`la180_core_shell_eps5p0`、`la180_hollow_square_bar_eps4p0`。|11 月 20 日已评分条件的历史回放。8 件材料，保守按 7 个形状模板聚类。|`research/limited_aperture_routed_dr_20261120/.runs/public`。[实验手册数据目录](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/catalog.html)|
|6|`carve2_austria_r02`。`austria_eps3p5_400MHz_limited180`、`austria_eps4_400MHz`、`austria_eps4_400MHz_sparse8tx`、`austria_eps5p5_400MHz`、`austria_eps7_400MHz`、`austria_eps3p5_600MHz`。|一个已曝光的 Austria 模板。与历史半环的三个 Austria 条件共父模板。|`evaluation_assets/online/manifest_austria.json`，原物理来自 TOP。[TOP 报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/top_venue_killtest_20261120/) · [实验手册数据集](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/datasets.html)|
|2|`tm_information_boundary_20261202`。`tm01__d2p5__a360__n10` 与其派生 `tm01__d2p5__a360__n10__dir3_lossless`。|一个已公开闭壳标本。仅原固定损耗模型继承严格箱约束证书。|`.artifacts/tm_information_boundary_20261202/online` 与本地证书输入。[闭壳复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/reproduce.html)|
|22|`carve2_fresnel22_r02`。`fresnel_2001_*_2GHz__{continuous,interleaved}` 四条、`Foam*Diel*TM_*GHz_*tx__dualhold__dir3_recip_unique` 六条、`fresnel_2005_*TM_{6,8}GHz__{continuous,interleaved}` 十二条。|历史采集与已评分配置。2001 两件、2005 三件实物。每件的频率、发射配置及拆分保持配对。|`evaluation_assets/online/manifest_fresnel.json` 和本地独立评分包。[TAP 原始与配平来源](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/) · [实验手册数据集](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/datasets.html)|

表中的 `evaluation_assets` 来自 `.artifacts/carve_isp_20261201/track2_cascade_carving_net/`。完整数据路径和材料约定见 `DATA_CONTRACT_ZH.md`。历史半环九条条件与先前 20、24 件合并后有 52 件材料，按共享形状保守聚类为 51 个单位。

20 个新增 120° 派生视图逐元素复用了父观测对应的入射、接收、粗细材料、细网清洁场和错位留出。降到 7 个发射和 14 个接收后，噪声按原裁剪方向恢复至清场范数的 10%。单位噪声向量最大的绝对差为 \(5.53\times10^{-16}\)，入射相位的最大相对复算差为 \(4.27\times10^{-16}\)。

六条 2005 原配置各去掉 8–33 个内部重复互易拟合端口，处理规则与配平数据保持一致。全部 22 个训练和评分数据的保留值与原始复散射场逐元素相同，标准双留出与训练的互易边交集为零。两个物理端点在任一角色都未出现在训练的数据另有严格子集。
