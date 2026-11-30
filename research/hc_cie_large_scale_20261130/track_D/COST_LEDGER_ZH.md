# Track D 实付成本与停机边界

## D1 三臂

| 合同 | 实际观测数 | 累计壁钟秒 | 累计进程 CPU 秒 | 仿射近端算子搭建壁钟秒 |
|---|---:|---:|---:|---:|
| 旧路由归档 | 260 | 1,210.42 | 1,150.50 | 旧收据的分支口径见名册 |
| 连续虚损 | 260 | 2,112.66 | 1,910.38 | 443.93 |
| 同一统一算子，零剂量 | 260 | 2,111.95 | 1,914.11 | 440.82 |

两种新臂使用同一 RTX 4060 和固定 300 更新，单线程队列完整墙钟 4,235.15 秒，520/520 预测封存、零求解失败。旧路由按实际日志有 152 个原频 DR、100 个封顶虚损 CIE 和 8 个无损 Hard-CIE。原 DR 为 300 更新，两个 CIE 分支为 900。新组的迭代变量为 c64，仿射近端全程 c128。开始前保留首轮起跑错误、剂量折点和求解精度不合格的尝试。原频审计、载入、算子构造、逐步费用和保护详见执行账。

同机归档的前后调度和同时 GPU 负载有差异。表值是这些具体运行的实付时间。原路由与新统一的性能差异包含物理投影、原频选择、实际更新以及精度。 [D1 正式和早期执行账](sub1_unified_operator/results/EXECUTION_LEDGER.json) · [同机负载记录](sub1_unified_operator/CONCURRENCY_NOTE_ZH.md) · [旧路由实际账](sub1_unified_operator/OBSERVATION_LEDGER.csv)

两个有端点的早期失格计算共留档 122 臂，已完成部分耗时 465.60 壁钟秒、443.41 CPU 秒。中止时尚未完成的单臂没有独立成本回执。最终数值资格在 CPU/CUDA 分别用 73.91/73.03 壁钟秒。封存后的完整离线评分用 38.64 壁钟秒、68.17 工作进程 CPU 秒。 [离线覆盖和计费](sub1_unified_operator/results/PAIRED.json)

## D2 二维合成

| 工作 | 设备与端点 | 实付 CPU 秒 | 说明 |
|---|---|---:|---|
| 39 次细网物理生成 | Mac，96²/150² | 85.28 | 最大状态缺陷 $1.99\times10^{-8}$，最大互易相对差 $3.23\times10^{-8}$ |
| 原盲反演，最多 100 步每阶段 | Mac，604 | 1,156.9 | 以对象为单位分片，含一条异半径连续控制 |
| 原盲反演，最多 100 步每阶段 | XINAN，964 | 10,724.1 | 初次缺 `threadpoolctl`，实际重启前无已算端点 |
| 原盲反演，最多 500 步每阶段 | Mac / XINAN，各 24 | 196.2 / 1,031.8 | 固定目标的长日程，保持同一对象同机 |
| 独立复场、材料和共用轻校正 | Mac，808 组条件任务 | 195.5 | 含 48 个长端点的六步全波校正，共 33.5 CPU 秒 |

Mac 628 个原始优化约 894.0 秒墙钟。XINAN 988 个原始优化约 1,578.8 秒墙钟。耗时由线程、CPU 核类和并行负载影响，布局比较始终留在同一个对象和主机内部。逐次审计、已完成阶段及每个条件的物理再评分均可追到回执。 [二维逐条件时间](sub2_interleaved_hardware/synthetic/run/METRICS.csv) · [数据生成收据](sub2_interleaved_hardware/synthetic/run/MANIFEST.json)

回收已解压并验收的本轮重复中转包 126,120,237 字节。Mac 正式预测和 XINAN 的全检查点保留。 [二维回收记录](sub2_interleaved_hardware/synthetic/scratch-removed.jsonl)

## D2 Fresnel 与三维

Fresnel 10 CPU 秒主合同有 544 个原始盲拟合，共 5,245.9 CPU 秒。8 秒前缀的附加校正独立付 1,079.0 CPU 秒。主账物理预测到两个空场标定和三套留出共 167.8 CPU 秒。30 秒预先选择的八条件共 64 臂，1,750.3 CPU 秒，离线复场 15.0 CPU 秒。最长预算仍按实际到达阶段理解，发生合法到时的指标和源/收留出照常留存。 [实测主阶段和分机账](sub2_interleaved_hardware/fresnel/COSTS.json) · [30 秒离线账](sub2_interleaved_hardware/fresnel/long30/COSTS.json)

三维 Mac 24³ 全波生成 60 组带来源的训练/独立场约 274.52 墙钟秒、123.59 CPU 秒。RTX 4060 的 48 个 12³ 盲拟合均为 32 个接受步，用时 341.51 墙钟秒、336.92 主机进程 CPU 秒。固定步保证比较各阵列的端点，实付线搜索、正/伴随 RHS 与 Green 调用分别登记。原频离线评分 52.82 墙钟秒、32.72 CPU 秒。 [三维生成](sub2_interleaved_hardware/vector/acquisition/cost.json) · [GPU 拟合](sub2_interleaved_hardware/vector/online/cost.json) · [独立评分](sub2_interleaved_hardware/vector/evaluation/scoring_cost.json)
