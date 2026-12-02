# 方向 3 原始任务

任务目录 `.artifacts/breakthrough_20261202/dir3_sampling_routed_ap/`。

- Orchestrator 为 Sol，负责全套采样算子、Routed AP 2.0、有限孔径与暗室盲测、独立核验及交付，具体工作由 Sol 及子代理执行。
- Astra Max 主导 OSM/DSM/LSM 到定量物理初值的理论、11 月 20 日 `Routed AP` 的隐藏传播投影数学结构、反例及裁决。
- 按需运行 `python3 tools/neon_review.py` 隔离审稿，遵守 AGENTS.md 和零泄漏。Mac CPU 可做 24²–60²，禁止干扰 XINAN RTX 4060，若确需 GPU 则礼貌排队。
- 先读 `research/limited_aperture_routed_dr_20261120/REPORT_ZH.md` 与 `research/tm_information_boundary_20261202/REPORT_ZH.md`。检验 11 月 20 日的路由效应及 2.5λ 闭壳的原频严格错误盆。
- 第一阶段为 0.05 秒非迭代全局拓扑跳盆。系统研究 OSM、DSM、LSM、以及多静态聚焦在闭壳、多目标、180° 与真实暗室上提取形状和空腔，只根据已观测的 Y 用 1–2 物理标量在原频无损全波目标严格优于空气才纳入反演。孔径拉伸时原频验收须能拒绝误导图。
- 第二阶段将 P_N G^H G P_N 的强传播子空间迁移到按源掩码 S_s 和 Soft-Visible CIE，分别检验独立 Routed AP-CIE 与 Sampling-Init + Routed AP-CIE，在相同底座上做 2×2 因子分解。
- 有限孔径数据包括 Part 1 新 20 件 2–4λ 的 180°、120° 与满环 10%／20%，SRAP 24 件的 180°、120°、同侧与对侧线阵，Austria 六条件（180°、稀疏 8Tx、εr 4／5.5／7、600 MHz 为重点），以及 tm_information_boundary 的真实 2.5λ 箱约束严格败点。报告 20+24+9 件有限孔径物体，分清曝光、重复材料与条件。
- 暗室包括 Fresnel 2001 的 4 配平（重点连续遮挡）及 2005 的 6 原组和 12 配平（连续与交错），严格去互易的未见源与未见收双留出。
- 同实盒、同弱先验、同实付墙钟和原频无损全波选点，比较 Soft-Visible CIE、Hard-CIE、NIE、SOM、DBIM、纯 PR reset、Sampling-Init + Soft-CIE、Air + Routed AP、Sampling-Init + Routed AP。
- 交付 `THEORY_SAMPLING_ROUTED_AP_ZH.md`、`REPORT_DIR3_ZH.md`（95% CI、闭壳正反例、实测双留出盲图及 IEEE TAP Go/No-Go）、`REPRODUCE_ZH.md`、独立核验回执。
