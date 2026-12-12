# 本轮研究问题、来源与恢复次序

母文为 Zheng Huijie 的 *Active Multiport Calibration and Port–Maxwell Inverse Scattering*，2026 年 12 月 v8。工作树位置为 `research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf`。输入优先级为本轮要求、[物理主张](CLAIMS_ZH.md)、各臂推理前合同，再到补充诊断和既有评分。原论文已有数字与对象均已曝光。合成生成者为 Inv_SLAM 的对应母实验。本轮 PM-P4 使用独立样本估计误差矩，对旧件做隔离重放。

|来源|冻结问题|原实现或材料|本轮新增|
|---|---|---|---|
|表 7|在两套网格和两种阵列同时降低材料误差且不损失两项留出预测|`port_maxwell_highres_3d_benchmark_20261211`，根目录和 `mps_16x32`|[独立先验](A_PRIOR_ZH.md)、[推理与预算](A_FREEZE_ZH.md)、[离线反事实](A_AUDIT_ZH.md)|
|§5.4|检验 75 dB、16 次平均、±2° 与 ±0.5% 条件下的 0.513|`port_maxwell_full_audit_remediation_20261211/e_closed75_average.py` 的负时谐版本|[闭腔合同](b/FREEZE_ZH.md)、[风险预报](b/B_DIAGNOSTICS_ZH.md)|
|24 码|区分触点错档和单触点相位跳变|表 7 中 12³ 开关训练波，四频共同错码|[故障合同](c_codes/FREEZE_ZH.md)、[一阶传播](c_codes/DIAGNOSTIC_ZH.md)|
|§3.2|区分真谐振、相位故障与整格错频|`port_maxwell_full_audit_remediation_20261211/b_regime3_run.py` 的匹配板|[扫频合同](c_freq/FREEZE_ZH.md)、[曝光后早停诊断](c_freq/STABILITY_FREEZE_ZH.md)|

原请求要求给出热噪、背景标定、开关幅相、细粗网四项传播模型，分析小噪声一致性、预测误差量级。比较热噪 L2、总协方差白化、Huber、Student t、复数 Lp 迭代重加权与相位解耦。实测纯高斯代价并保留反例。输出为中文报告、矢量图和完整复算入口。后续增加算力要求，尽量把 CPU、内存与 GPU 重任务放在远端，允许使用 Colab T4 或 L4。已完成的组保持配对不更换设备，未运行的新组使用可用的项目远端。

恢复时先读[交接](HANDOFF_ZH.md)和[研究报告](REPORT_ZH.md)。区分预先指定的判据与事后解释。评估新的方法需另行冻结，在新材料或新负载上重新计数。旧体模的噪声、频格、初值和采集视图均保持配对。
