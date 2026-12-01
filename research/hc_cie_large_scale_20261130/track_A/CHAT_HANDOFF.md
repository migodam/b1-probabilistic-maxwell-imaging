# Track A 研究交接

本轮冻结合同已完成。主组有 12 件独立材料，在五个反演网格和六档采样重复测量。压力组另外使用四件独立材料，在四个对比度峰值和三个末频重复。原带噪数据与独立复场分别存档。 [完整报告](REPORT_A_ZH.md) · [冻结合同](FROZEN_A_ZH.md) · [复现步骤](REPRODUCE_A_ZH.md)

留出预测沿用独立发射。各反演按当时已付的原 Maxwell 训练目标选点，材料门由全图 L2、内部 L2、IoU 同时判定。240 条主组、360 条采样、96 条压力及 300 条算子对照的全量核验位于独立回执。 [全量核验](verification/formal_all.json) · [统计表](results/final/TABLES_A_ZH.md) · [逐轨迹结构数据](results/final/RESULTS_SUMMARY.json)

材料恢复与算子效率分别判读。九点复预条件在原前伴合格率和同机墙钟上取得了可重复的改进。足采样改善了多件未见源的场误差，材料达标集合在每个网格的六档采样中保持不变。两臂的全部达标轨迹已由低频暖图达标，高对比压力为 0/96。上述结论适用于本轮实测配置和墙钟。 [九点实现](large_helmholtz.py) · [方向保护开发对照](results/development_low_field_projection/PROTOCOL_ZH.md)

解包时把来源、各频率原始数据、全量分析及所需开发包放到同一目录。原案号和端口索引保留。可先做无需 GPU 的原目标、原留出分数和逐件图复核，再按冻结预算重跑求解。 [原始归档](archives.html) · [实付阶段计时](verification/formal_stage_timing_r05.json)
