# 研究交接

本轮处理 32² 材料参数的可微亚像元全波检验。原请求与先验阶段规则见[原请求](ORIGINAL_REQUEST.md)、[主门槛](STAGE_GATES_ZH.md)及[适应性修正](REFINE_FREEZE_ZH.md)。当前正演材料试验只用父轮原五件解析几何。10 份 TM／TE 复场按同一个材料索引复用。Stage 1B 的参数更新只接收化名训练档。

## 冻结模型和资格

模型有 1024 个格内占比与 16 个双线性对比度节点。TE 在相同解码和状态上比较旋转逆介电张量与标量平均。最初 Q2 及约定的三组光滑子片矩未使 TE 壳训练与双未见进入 8%。适应性 3×3 子状态和固定外层步距计算使用 73,441 个传播未知量，壳 6.47%／6.77%，分离体 1.52%／1.47%。TM 与 TE 的实际生产切线、独立解析圆和 45 秒合成盲入口均有回执。[正演算子](FORWARD_METHODS_ZH.md) · [盲反演实现](INVERSE_METHODS_ZH.md)

## 读数入口

| 证据 | 入口 |
| --- | --- |
| 两阶段结论及同色标图 | [中文报告](REPORT_ZH.md) |
| 五件双极化的正演原频与独立重放 | [前向矩阵](evidence/stage1a_matrix.csv) |
| 同机的原前向三次交叉计时 | [前向费用](evidence/paired_forward_cost.json) |
| 所有在线运算的 45 秒和实际截止 | [原频账本](evidence/stage1b_online_ledger.csv) |
| 每种预算的可用候选、缺失、耗时和严格资格 | [原频前缀](evidence/stage1b_native_prefixes.csv) |
| 独立细网端口、连续材料、真腔和分体指标 | [空间与端口评分](evidence/stage1b_independent.csv) |
| 触发决定逐条核对 | [阶段裁决](evidence/stage1b_gate.json) |
| 公式、文献、独立重放 | [推导](THEORY_ZH.md) · [排重](LITERATURE_ZH.md) · [Astra](REVIEW_ASTRA_ZH.md) · [Neon](NEON_SUMMARY_ZH.md) |
| 复算 | [步骤](REPRODUCE_ZH.md) · [代码和数据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/subcell-interface-inversion-20261202) |

Stage 1B **NO-GO**。单 Born 45 秒下，张量法在三件重点 TE 的连续材料与独立双未见均未超过最佳基线。闭壳未封腔，细缝的两条介质和空气缝未同时恢复，分离体检测了两个不同真中心并产生 18 个假体。Stage 2 的新标本计算保持未触发。[完整门槛结果](evidence/stage1b_gate.json)

样本单位为独立材料或实物。五件材料有父轮曝光史，多个极化、接收子集和起点保持配对。窗口、频率和无耗盒属于本轮固定合同。三件 TE 机制标本即使全胜，单侧精确符号检验为 0.125。报告成本引用 Apple M4 实测，包含比材料图更细的场状态。
