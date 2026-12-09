# 开关板交接与复现

2026-12-09 · Inv_SLAM

工程首件使用 2P_C、2P_R 及同板校准件，2P_SHARED_C 为保留的故意失效对照。PARK 做无跳变。4p 按照 A 环装配，B 边先保留实物跳线和对地 park。含串联的板要保留独立第三臂的走线空间。数值验收请同时看外推原波、\(p\) 面负载跨终止变化、\(\Delta U(q)\) 和分支。仅看原波会漏掉上游跳变和尾部反例。

- [器件、BOM、控制和 PCB 接口](hardware.html) · [逐引脚网表](pcb_connectivity.csv) · [状态字](switch_table.csv)
- [测量及签收规程](sop.html) · [实测清单](reproduce.html) · [合成 Touchstone](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/port-maxwell-hardware-bench-20261209/touchstone_examples.zip)
- [逐点频率结果](results/frequency_evidence.json.gz) · [扫描统计](results/summary.json) · [组合旁路和漂移](results/layout_margin.json) · [串联积分](results/series_dwell.json)
- [求解器](bench.py) · [实验核心与分支诊断](calibration.py) · [全波盲测评分](field_compare.py)

## 科研证据来源与判定

- V5.1 主报告 §2.3 和 §2.5 用了 \(O(n^3)\) 辛初始化、五态分支和下游串联。§5 独立核算式子并把物理 VNA 验证列为下一项。伴随技术报告 §7 的旁路旧代码用跨端电容且把原波误差除以目标变化。现有实装数据缺口使副板间共源控制、飞线和频带色散都需要台架确认。
- 2026-12-07 桥图给平面环的平方割及隐藏端口的 Schur 条件。4 端口平面板的四边连通依赖平行物理边，四个顶点的简单图最大度为三。2026-12-08 在位补偿给不同残留份额及独立共同标定后的主角损失。对任意目标和寄生，第三状态与局部正性不提供无条件唯一性。 [桥图](../port_maxwell_bridge_graph_20261207/) · [在位补偿](../port_maxwell_adaptive_20261208/)
- Sol 独立实现了辛与 GLS 核和下游切线，Astra 复核参考面、硬件负对照、独立末端与真实插拔风险。Neon 在隔离 CLI 项目读原报告和旧电路证据，提出不拆接的失配双差与用未拟合第三臂反证分支。复电容需要两个独立夹具/批次核验。第二轮 Neon 返回经工具验证的研究回复；本轮结论依据可重放结果和硬件约定。

## 当前台架状态

数值模型、2/4 端口 Touchstone 的实际文件读取、匹配 pair 重组、驻留终端复失配修正、launch 逆嵌、旋转馈路、S 域留出与 H-4 的独立复波评分入口都已跑通合成对照。基准两臂不能签收为全频段 Regime III 校准。第三臂及 16 倍接收积分只在所测 RLC 合成域通过。板厂实际叠层、Gerber、装配、校准券测量、两板 H-1 至 H-3 和三维腔体 H-4 暂无实物结果。

建板继续点是贴片变体和面板件的 DFM、TDR 和端接不变量。口间 35–50 dB 仅有独立匹配路径的模型依据，2 fF 设计量级需以空白、独立小电容校准件和原波双差共同认证。相同上游状态和相同 DUT 夹紧是全部配对的前提。所有测试中的端口、噪声、负载和频率只分组，独立实现按每个参考实物或 RLC 模型计数。
