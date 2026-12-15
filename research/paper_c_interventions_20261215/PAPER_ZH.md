# Paper C 的修改稿要点与验证顺序

[三页英文补充稿](paper_c_addendum.pdf) · [LaTeX 源文件](paper_c_addendum.tex)

**建议把主问题压到一句话。** 仪器端和器件之间有未知耦合时，哪些已知干预足以确定校准映射，什么证据还能支持对裸器件的解释？

读者应当在第一页看见两个不同的答案。一般前端至少要五个并联增量，互易前端用特殊四态就能解除代数歧义。另一方面，若电磁场跨越串联参考面，即便测量残差接近零，也可能恢复了错误的裸器件。

## 对送评稿逐段处理

|送评稿位置|保留和补写|证据与需要收窄的措辞|
|---|---|---|
|第 1 页摘要及引言|从无法断开 DUT 的问题起笔，把“最少”限定到整矩阵、每频、同一未知前端。|把公开器件实测与合成前端写在同一句中。不要在摘要并列两组不同的 72/72。|
|第 2–3 页参考面图与合同|保留 a、p、q，图上加画跨越串臂的旁路和 q 端独立外测。|将并联定图、背景差分、器件串联三种权限分列。加性模型只保留一个失效例。|
|第 4 页定理 1|在原充分性前加四子空间下界。定理 2 改为互易四态和偏频失效。|一般四态仍有连续歧义，普通互易四态有离散歧义，特殊四态存在唯一解。图 1 配双无源反例。|
|原辛优化和桥接设计|保留 $D^TD=I$ 与为什么标签和连通桥有用。|大阵列同步、图割、边界回缩放补充材料。未实现的大端口特殊标准保持为数学构造。|
|实验一|对四态及五态逐项核对零度、干预与代价，报告新的 12 件配对。|最低误差与最低读数是不同优化目标。用误差和拒绝率同时作图。|
|实验二|先提出同一前端假设，再对照同预算重复、局部插值和估计时间变化。|常速酉变换与生成模型匹配。逐态误差保留失败。|
|实验三|四口访问 16 口的等观测反例及真实权限，保留最强的稠密监测。|明确单频与换接、原文算法适配、配对成本。完整矩阵和未见波并列。|
|独立验证|以三维屏蔽微带结束主文。|开窗和移位是两种失败。三维网格绝对误差仍在，写明未做台架。|
|附录或后续独立论文|三臂见证、宽带拟合、64 口压力、全部时序和网格表。|此前结果保留原入口，避免跨研究挪用成功率。|

[理论与反例](THEORY_ZH.md) · [实验正文](REPORT_ZH.md) · [实测 DUT 的既有来源](../tmtt_active_calibration_flagship_20261213/index.html)

## 可供作者修改的英文摘要

**Minimum Shunt Interventions for In-Situ Calibration of Coupled Multiport Networks**

We study the number of known shunt interventions needed to identify a fixed multiport error transformation while a device remains connected. For full matrix measurements at a single frequency, four shunts leave a continuous ambiguity for a general coupled transformation with two or more ports. Five suffice. Under reciprocity, a complex symmetric load with a single Jordan block reduces the minimum to four. We give a two-port realization, derive a bounded-error passivity test for rejecting the second branch away from the design frequency, and construct indistinguishable passive networks when rejection is impossible. In twelve simulated fixture–device pairs, the test avoided a fifth shunt at 835 of 972 frequency points without added attenuation and at none with 15 dB of additional one-way attenuation. We also examine drift within a scan and distinguish partial-port characterization from calibration of the accessible channels. In a separate three-dimensional Maxwell model, opening an aperture across the switch plane preserved the shunt-side wave fit to numerical precision while biasing the recovered device admittance by 2.18% at 4 GHz. These results motivate an independent verification load on the device side. The switched fixture has not yet been measured experimentally.

## 首件台架如何挑战三个解释

现有[二口和四口硬件方案](../port_maxwell_hardware_bench_20261209/index.html)可沿用。这里给出本次结果新增的判别步骤，以下均为待执行方案。

1. 独立表征两档对地电导、标签、桥、混合 LC、串臂和两个留出负载，给出复矩阵不确定度与重复装接统计。误差界应同时包含标准表征和读数误差。当前证书只覆盖后者，无法直接宣称实板认证。
2. 选有独立裸 DUT 校准记录的两口器件。验证时允许外部参照在实验前后断接，在线算法只拿已知标准和在位波。保留连接器扭矩、温度和弯缆前后记录，避免把参考本身的重复安装误差归给算法。
3. 先固定线缆，再做慢速共同弯折、单线弯折和开关状态相关扰动。每次保留状态时刻、原始双向矩阵与实际时长。比较六态、十二态与原点共享，固定总积分时间再配对一次。
4. 同一块板更换封闭和开孔隔板，再移动整个并联组。分别留出 p 侧与 q 侧标准。若 p 侧通过而 q 侧和裸值偏离，优先排查串臂旁路与环境变化。若 p 侧也偏离，先核查并联增量参考面。
5. 记录四态获准、补测和仍失败的比例。报告每件的实际节拍及失败波形，同时给独立 16 项可断接校准的参考误差。单靠拟合残差或正实性不足以接收硬件。

**文献和署名边界。** 讨论中关于研究风格的意见只用于组织问题。四子空间有既有数学文献，尚未完成微波校准方法的系统优先权检索。作者可参照 [T-MTT 投稿说明](https://mtt.org/publications/t-mtt/information-for-authors/)核查独立验证、测量和披露要求。本轮推导整理、代码、图表与文字由 AI 辅助完成，作者仍需审定。原稿和作者署名均未改动。
