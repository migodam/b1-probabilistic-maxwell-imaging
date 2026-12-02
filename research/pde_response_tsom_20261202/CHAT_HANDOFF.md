# 路线 B 交接

入口为 [任务原合同](ORIGINAL_REQUEST.txt)、[报告](REPORT_ROUTE_B_ZH.md)、[Astra 公式与裁决](THEORY_REFINEMENT_B_ZH.md)、[复现](REPRODUCE_ZH.md)。算子/空间开发采用固定七例与四种种子。原材料偏差导致状态优势消失，四个单频 Mac 队列只验证一个冻结算法，RTX 缩为两个材料、三个注册网格。

Mac 已付轨迹和封存独立评分应从 `online/`、`scoring/` 与 `dispatch/mac_campaign.log` 汇总。第 2 层按 [缩量回执](LAYER2_DECISION.json) 执行。冻结定义写在 [Mac 合同](FROZEN_MAC.json) 和 [数据来源](DATA_SOURCES_ZH.md)。

RTX 守护只接受后端真实完成回执。先看 `dispatch/xinan_wait.log` 和 `dispatch/returned/routeb_narrowed_v1`。收到一组完整 14 条后，独立评分守护会按原网格与留源掩码复算。不要重复启动存活进程。CUDA 有实际数据后刷新报告和归档。 [RTX 计划](dispatch/plan.freeze.json) · [计分协议](SCORE_PLAN_ZH.md)
