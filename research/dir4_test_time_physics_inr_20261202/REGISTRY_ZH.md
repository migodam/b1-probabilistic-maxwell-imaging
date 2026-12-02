# 数据与算子登记

`dir4_test_time_physics_inr_20261202` 继承 Base Polarization、Part 1 Austria、Part 1 Fresh20、SRAP Main24 和 Fresnel 两次公开暗室采集。五组主 TM 计划 669 条观测条件。附上 base 父 TE 与三档逆网格后的拟合观测共 694 条。每行给完整 ID、独立单位、父测量、原频及掩码信息或来源。 [机器登记](evidence/observation_manifest.json) · [数据资格](DATA_VERIFICATION.json) · [已评分覆盖](evidence_tables/coverage.md)

跨阵列噪声重放是新增观测。五阵列在四个幅度下共享同一实际父噪声方向。第六阵列每物件用冻结的全环端口子集，已派生的合法训练输入可由源档重建。提供 24 件原参考的独立固定方向接收组。 [噪声与阵列](COHORT_TOPOLOGY_FREEZE_ZH.md)

`em.Wave.solve/jvp/vjp` 为实材料标量 TM 电流消元、畸变切线及隐式伴随。`fields.Field` 为 RFF、SIREN 及轮廓／对比分支的连续实盒坐标场。 `audit_subpixel.py` 用已封存的同一材料分别做单点、面积和加密传播复算，独立有限体积档为 73／109 点每波长。 [梯度双精度回执](INR_VERIFICATION.json) · [核验合同](SUBPIXEL_PROTOCOL_ZH.md)
