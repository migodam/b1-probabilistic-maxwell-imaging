# 研究路线与接续

用户要求保留 P4 初轮，并在第二轮同时检验材料与未见波、漂移和故障。研究问题见 [OBJECTIVE.md](OBJECTIVE.md)。文中的项目内路径以 Inv_SLAM 为根。远端重计算，工作区中只进行代码与小规模的核算和制图。

- [物理主张](CLAIMS_ZH.md)先于实验。[谱分解与读出反事实](PLAN_A1_ZH.md)在 24 个旧先导上已完成。[追加的路径积分](PATH_ZH.md)由局部闭合误差触发。补充检验仅用于解释第一轮。
- 先验开发经历 [粗网失效与重构](DEVELOP_ZH.md)。第二轮的 A 成像和 C 三维故障重放共用 [冻结的物理网格、先验与上限](PLAN_IMAGES_ZH.md)。另有 [传统 L2 系统对照](PLAN_CONTROL_ZH.md)。保留共同求解器和跨系统两种比较。
- B 见 [采集](b/ACQUISITION_ZH.md)、[冻结](b/FREEZE_ZH.md)、[八延迟消融](b/DELAY8_ZH.md)与[调度](b/DISPATCH_ZH.md)。C 见[码层冻结](codes/FREEZE_ZH.md)与[扫频冻结](freq/FREEZE_ZH.md)。各自先封存后评分。
- 输出记录与重放说明见 [交接](HANDOFF_ZH.md)。不按分数替换主终点，不把多种网格、频率或故障前缀合计成新对象。

- [封存后的偏差加密](REFINE_ZH.md)在旧件上作探索，由[六件独立迁移试验](FRESH_ZH.md)检验同预算机制。[支撑表示](SUPPORT_ZH.md)保留原有七个评分阈值。
- [逐件交集](PAIRED_ZH.md)、[留出噪声重测](HOLDOUT_ZH.md)、[匹配全波热噪](NULL_ZH.md)和[相跳识别下限](LOW_PHASE_ZH.md)分别检验不同层次的稳健性。
- 看到 C 的两条路线会有不同计算量后，完成[固定 23³ 的反事实与独立四码试验](BUDGET_ZH.md)。旧件的固定预算与新六件的检验单列。线上不允许访问生成底波，之前冻结的中网和训练偏差判据不变。
