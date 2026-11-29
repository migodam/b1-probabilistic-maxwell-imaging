# Track 3 研究交接

原问题是高源数能否让互易约束在粗空间防止反演跑偏。11-29 原报告和源码来自 HC_CIE_reproducible_bundle_20261129.zip。参考代码版本为 d8241668e3e284a6759bbdbf556408080523f720。

独立成像主线的本轮裁决为 NO-GO。B2 保留作同表示实测端口预测的条件约束，B3 保留作粗级消融。36 源最粗级的共同暗流约束占比为 27.2%–29.0%，两种锁在高源多初值的合成试验中各为 0/140 达门。B2 对 B1 的实测合并留出平均变化为 −5.15 个百分点，对经典 B0 的等 CPU 平均变化为 +0.59 个百分点。

配对机制和证据见 [中文报告](REPORT_ZH.md)。B1 与 B0 比较表示空间。B2 与 B1 比较全程互易。B3 与 B1 比较粗级互易。B3 与 B2 的粗轨迹相同，细级开始放开约束。优胜材料来自封存前已做的原物理训练审计。

| 入口 | 证据 |
|---|---|
| [求解合同](SOLVER_FREEZE.md) · [复现命令](REPRODUCE.md) | 主试验 120/120/240 步，增源保持接收器和参考总入射能量 |
| [合成输入](SYNTHETIC_INPUTS.md) · [实测输入](MEASURED_INPUTS.md) | 冻结观测、父档、掩码、原始源与校准 |
| [长细级复算](CONTINUATION.md) | Austria εr=7、36 源半环，五初值，细级延至 960 步 |
| [观测登记增量](catalog_delta/OBSERVATIONS.csv) · [逐案秩谱](results/scale_audits.json) | 156 个观测 ID 与全流、共同暗流和掩码暗流谱 |
| [原物理预测封存](PREDICTION_SEAL.json) · [评分表](scores/scores.csv) | 逐案材料与端口指标，保留原选解、终点和共同时间前缀 |
| [代价表](scores/timing.csv) · [逐初值结果](scores/basin.csv) | 按源数、方法及实际完成工作量核对 |

本地 runs 和 runs_long 保留逐臂原材料候选、两个辅助电流端点、时间和每次原物理审计回执。两次解除互易时数值截断失败的预检与修复证据在 smoke、smoke_v2、smoke_v3。实测原始资料、派生观测及逐通道复场保存在本地。公开材料图和评分记录可用于复查报告。

Neon 用独立 CLI 项目核对了原报告、投影器和 Twin 的原始采集，调用回执保存在本地 neon-01。Astra 的 [独立复核](ASTRA_IMPLEMENTATION_REVIEW.md) 给出盲评分后的反例和费用口径。Track 1/2 的联用属于待验证的交互效应。
