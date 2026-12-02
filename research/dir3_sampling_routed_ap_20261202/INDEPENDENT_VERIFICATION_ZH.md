# 原频盲测独立核验回执

## 数据完整性

Sol 的数据复核验证了 215 对训练和独立评分记录。五个原始 `.exp` 重建后，22 套 Fresnel 的合法训练和三类评分复场均逐元素一致。22 组训练与评分折的无序物理互易边交集为零，六个原组拟合内各去掉 8–33 条重复。较严格的物理源收双未见子集单独计分。Part 1 的 20 套 120° 裁剪在原洁净场和同方向噪声上逐元素复算。 [数据核验](data/AUDIT.json) · [移植重建检查](data/PORTABLE_AUDIT.json)

## 独立原频重放

完整的 215×10 主矩阵已封存。2,150 条全部评分，零缺失、零求解异常、零复核标记。独立求解器用逐格直接索引构造 Green 相互作用，再以电流方程的支撑稠密 LU 或独立 LGMRES 重放。最大相对电流状态残差为 \(2.00\times10^{-10}\)。在线原频拟合复场和独立原频重放的最大差为观测范数的 \(2.20\times10^{-8}\)。主实验同机组内按 6/18 s 上限筛选，实际完成主盲跑 2,674.1 s，在线工作进程累计 1,797.58 CPU s。 [全量重放回执](results/audit/independent_replay.json) · [逐臂原波误差](results/audit/scores.csv)

## Astra Max 的独立裁决

Astra Max 直接读取封存材料、复场端口和只读评分记录，独立复核 22,285 个合法按时原波候选。入选材料没有使用晚于上限的候选。主指标与所有复数留出评分的独立重算差均为 0，在线计分目标与独立物理重放的最大差为 \(1.70\times10^{-9}\)。四臂的对象层面配对均重新求 95% 区间，投稿判决为 **No-Go**。B 和 D 对同一观测实际用同样的数组种子为 185/215。 [Astra 独立审阅](ASTRA_VERDICT_ZH.md) · [独立统计算法](astra_verdict.py) · [数值回执](results/astra_verdict.json)

闭壳的两个模型各自用 160-bit 区间算术验出 1,024 个向盒内坐标斜率严格正，并有明确的较低可行材料。主时限错过的有限幅候选在封存后逐一以独立 LU 重放。每套的 12/16 个低于认证坏点。最佳相对材料 L2 仍为 1.1143，空腔 IoU 为 0。 [区间证书](CLOSED_SHELL_VERTEX_AUDIT_ZH.md) · [有限幅复算](results/shell_menu_audit/summary.json)

## 次级证据

同秩随机路由与谱路由为 60×2 次按同一上限付费的封存重放。两种闭壳合同 30 秒验证为 20 臂。公共轻校正为 215×10 条。三项原频独立评分分别核验 120、20、2,150 条，均为零缺失、零求解异常、零复核标记。返波审计独立完成 60 个固定材料计算，原六个 Fresnel 条件的最大掩码块中位覆盖为 19.4%。[同秩路由回执](results/route_control_audit/independent_replay.json) · [闭壳加时回执](results/shell30_audit/independent_replay.json) · [轻校正回执](results/correction_audit/independent_replay.json) · [全波返波](results/route_return_audit.json)

No-Go 裁决采用封存的 6/18 秒主比较。次级预算和固定状态计算按各自合同判读。环境、训练封存及 `.exp` 重建入口均已保留。 [复现](REPRODUCE_ZH.md)
