# AVL-CIE TAP 验收交接

## 纯物理的正式门槛

同一公开分流版本重跑 84 个观测并通过三道门槛。Austria 通过 6/6，R13/R14 有 26/72 件高质量、0 件失控，Fresnel 2005 未见源误差中位 .277630，Twin 6 发 .299346。14 件低频材料回到均匀背景，全部记为恢复失败。低频恢复来自 300 步原生 DR，六条经典实测来自无损 Hard，非零虚拟吸收的直接证据来自 Austria 条件。历史成熟 DR 在同一高质量阈值下得到 46/72 件。[正式联合门](results/repair06_stage1_gate.json) · [原版失败](results/stage1_gate.json) · [独立复核](ASTRA_GATE1_REVIEW_ZH.md)

## 网络和尺度

三个网络各有 237,826 参数，用 1,536 件独立新材料拟合、192 件独立新材料选权重。首批 72 件上两级网络原图各为 0 件高质量，最终 16 件全来自已付短物理。六条经典实测均退回短物理，留出源中位 .890。两组全新材料的单参数减幅试验均未通过各自预定判据。[冻结权重记录](weights/WEIGHTS_FROZEN.json) · [训练与测量审计](LEAKAGE_AUDIT.json) · [实际网络路由](results/network_diagnostics.json) · [独立复核](ASTRA_STAGE2_REVIEW_ZH.md)

八件压力材料的 16 个 256² 无损状态全部合格。64 个粗网格视图 × 七方法共 448 次反演，终点状态数值全部合格，90 步预算下高质量恢复数为 0。两个材料的四个条件追加 900 步、五物理法共 20 个曝光复算，均未进入高质量。原频与自适应吸收在简单 Krylov 合同各为 0/32 合格。使用共同九点预条件，8 个原频与吸收配对均合格，自适应虚拟吸收墙钟加速中位 .990 倍，固定强吸收 1.298 倍。[二维压力原表](results/pressure_final.csv) · [长预算](results/pressure_long_probe.csv) · [算子配对](results/pressure_robust_krylov.json)

## 全量结果与投稿裁决

正式冻结评测的 1,912 个新预测全部可读，覆盖 260 个实际观测文件。72 个物理观测别名与前阶段的已付预测补齐 332 个观测 ID 的八个主方法。四阶段共 2,948 条新评分、1,204 条以前一轮成绩作为溯源的记录、1,008 条方法级等观测别名。七个主表按原 96 件、满半环、Austria、噪声、六阵列、压力及 Fresnel 分组。22 条 Fresnel 均未采用级联候选。2001 四个布局的长纯物理未见源、接收中位误差为 .142、.098。配平交错布局的两类留出在八个频次均改善。当前完整 AVL-CIE-Net 的投稿裁决为 No-Go。[七表与等色标图](TAP_BENCHMARK_REPORT_ZH.md) · [配对统计](results/paired_final.md) · [独立裁决](DECISION_ZH.md)

## 计时与源码

同一 XINAN 的 32²/60²、900 步 CPU/CUDA Soft-CIE 配对热加速为 15.5–19.1 倍，GPU 耗时 1.50–3.74 秒。60 步短程热加速为 1.06–1.42 倍。端到端热计时包括读取、预计算、设备传输、全部受计费迭代和原无损审计。冷计时加入进程启动和写盘。GPU 流时段含等待间隙。[16 组隔离计时](results/timing_pairs.json) · [复现](REPRODUCE_ZH.md)

已用于解算的源和接收保持实际掩码。公开结果包含派生材料、预测复场与方法回执。Fresnel 原始观测按数据合同从原发布渠道取得。[总报告](TAP_BENCHMARK_REPORT_ZH.md) · [原始评分 CSV](all_results.csv) · [派生证据和权重 ZIP](campaign_evidence.zip)
