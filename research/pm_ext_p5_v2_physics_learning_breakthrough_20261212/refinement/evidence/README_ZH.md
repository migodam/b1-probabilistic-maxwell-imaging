# 证据索引

- 开发使用 validation.csv，完整选型使用 selection.csv 与 decision.json，硬件重复见 dev_hardware.csv。重复样本不进入二次投票。
- jobs.csv 为独立进程。forecasts.csv 为粗格、三次与五次试探后的完整读出。trajectory.csv 包括全波拒绝，inner.csv 还列出未送交原波求解的方向。transport.csv 单列同一 12³ 均值在两种网格上的首次原波评价。
- seal.json 列出三个分组和每件对应文件，replay.json 为封存和离线脚本顺序。front.csv 为独立的弯缆消融。common_start.csv 为三种细化器之间的起点和原波一致性。分数计算不使用这些差异选型。
- scores.csv 和 summary.csv 分别是所有方法和端点的逐件分数及六件汇总。paired.csv 为 A 减对照。pressure.csv 是 5 个已曝光高对比材料。ceilings.csv 是重复格阈值分割的几何上限。
- energy.csv 拆解均值误差和格内误差，swap.csv 在相同均值下互换细化器。direction.csv 给出各条盲波复向量的方向和幅度。以上均在封存后计算，重组材料未当作预测输出。
- timing.csv、account.json 与 amortization.csv 分列在线时间、开发成本和重复使用情景。fresnel_strict/manifest.txt 只列允许随数值包重放的实测派生量。
- material_pairs.csv、omit_one.csv 为解封后追加的描述性分析。正值始终表示 A 改善。两档先在同一物体内求平均，删件时同时去除两档。
