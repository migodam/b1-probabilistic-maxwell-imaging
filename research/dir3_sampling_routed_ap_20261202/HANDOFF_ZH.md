# 方向 3 研究交接

工作目录为 `.artifacts/breakthrough_20261202/dir3_sampling_routed_ap/`，对应用户原任务在 [ORIGINAL_REQUEST.md](ORIGINAL_REQUEST.md)。Sol 负责运行、实现与物理复算。Astra Max 负责理论、反例、区间证书与独立裁决。数据角色和算法冻结在打开主评分之前完成。

|入口|内容|
|---|---|
|[研究报告](REPORT_DIR3_ZH.md)|主结论、对照、闭壳判读及 TAP 门|
|[理论与反例](THEORY_SAMPLING_ROUTED_AP_ZH.md)|从 OSM、DSM、LSM 到定量初值，逐源弱接收路由、Green 投影及其边界|
|[预设协议](FREEZE_ZH.md) · [方法](METHODS_DIR3_ZH.md)|观测、因子臂、费用和对象聚类|
|[数据合同](DATA_CONTRACT_ZH.md) · [完整观测登记](DATA_REGISTRY_ZH.md)|193 套合成、22 套 Fresnel，源收角色与去互易|
|[复现](REPRODUCE_ZH.md) · [独立核验](INDEPENDENT_VERIFICATION_ZH.md)|公开数据重建、封存候选和复算|

原请求中的 9/9 指 180° 子组。+30.2%/+28.9% 指原 11 条有限孔径里的整体配对中位数。历史不受限对照还改变了反射形式，机制迁移用本轮同底座、同 PR 和同秩对照重新检验。

主矩阵的 Part 1 限角只含 10%，满环含 10% 与 20%。Fresnel 2005 六个原组在训练内各去 8–33 条互易重复，原双留出折保持。闭壳的固定损耗合同保持全部原算子，同读数另用无损逆材料，新增无损顶点证明见独立核验。

正式结果共 2,150 条，零异常、零评分标记。两大合成队列的合体改善区间跨零，五件暗室实物的双留出误差平均增加 0.00710，裁决为 No-Go。原频目标可下降而空腔仍被填错，见闭壳的完整 32 个提案菜单和 [Astra 独立裁决](ASTRA_VERDICT_ZH.md)。

等秩路由的固定材料模型审计覆盖 60 条配置，谱路线的经材料返波 RMS 相比随机中位比为 1.374。等墙钟的两臂独立评分共 120 条，成像和预测的效应区间跨零。轻校正 2,150 条和闭壳 30 秒对照 20 条均有完整封存与复算。 [次级核验](INDEPENDENT_VERIFICATION_ZH.md)

复现需要保留 `data/manifest.json`、独立的 `data/online/` 和 `data/offline/`，以及 `results/main/`、`results/audit/`、`results/summary/` 和次级结果。公开发行版本由 `reproduction/` 重建这些数据。实测原件只从 IOP 原作者页面获取。机器约束是 Mac CPU 在线运行，XINAN 的 GPU 保持礼让。
