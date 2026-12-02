# Dir5 · 研究交接

[中文报告](REPORT_DIR5_ZH.md) · [理论](THEORY_PHASELESS_RF_ZH.md) · [独立裁决](SCIENTIFIC_DECISION_ZH.md) · [复现](REPRODUCE_ZH.md) · [双精度回执](INDEPENDENT_DOUBLE_PRECISION.json)

## 下一轮引用的合同

接收链增加非共线的已知参考可以从功率恢复复场；带可验证先验的两个读数和无条件三个读数各有代价。把可切换散射体放在物体旁会改变原全波场。Fresnel 的严格功率臂、独立空场复标定和目标相干对照须使用各自的观测 ID。只有复数原始记录能离线生成本轮使用的纯散射功率。五个实物配置的 35 个物体频点是配对条件。

在一个固定的被动串联漂移模型中，两个状态要从漂移内侧分流才能得到完整阵列阻抗。由同一 S 矩阵计算出的外侧开关读数共享等价类。完整互易阻抗在 8／16／24 口只有 72／272／600 个实自由度。若要声称恢复 32² 任意实材料，需要其他能约束同一物体的独立物理信息或受限材料规格。

## 冻结数据入口

- `SYNTH_MANIFEST.json` 包含 Austria 六个历史条件与 16 件独立新物体。
- `measured/MANIFEST.json` 和 `measured/FRESNEL_PREDICTION_SEAL.json` 保存官方来源、所有严格或诊断观测及封存路径。
- `RF_MANIFEST.json` 包含 12 件 SRAP 的 108 个完整观测 ID。真材料和独立探针不进入盲反演。
- `synthetic_results/scores.csv`、`rf_results/scores.csv` 和 `measured/scores/fresnel_all_scores.csv` 为统一入口。复场相位制度、噪声和运行成本见各表。

实行物理台架验证时，接收参考的隔离、参考功率和独立空场相位，及内侧开关阻抗与状态间漂移稳定性，是形成原理论观测的仪器规格。开放更多端口或频率需要给出共享材料和重新采集的合同。 [阴性条件及适用范围](SCIENTIFIC_DECISION_ZH.md)
