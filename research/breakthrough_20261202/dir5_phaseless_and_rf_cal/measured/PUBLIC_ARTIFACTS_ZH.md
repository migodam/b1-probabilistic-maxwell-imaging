# 可发布的 Fresnel 证据

- 中文结果与复现说明为 FRESNEL_REPORT_ZH.md 和 REPRODUCE_FRESNEL_ZH.md。
- 公开可复算源码为 prepare_fresnel.py、fresnel_historical_split.py、audit_fresnel.py、seal_fresnel.py、score_fresnel.py 、report_fresnel.py、blank_power_diagnostic.py 和 export_fresnel_predictions.py。
- 归档出处、频带、空场校准误差与物理端口拆分记录见 MANIFEST.json、INDEPENDENT_INPUT_AUDIT.json 与 catalog_delta/。回执不含原始总场、空场或目标复数读数。
- scores/fresnel_all_scores.csv 和 scores/INDEPENDENT_SCORE_RECEIPT.json 是逐频逐端口组的误差摘要及费用。figures/ 是同色标材料原图和按物理留出端口的派生绘图。独立空场参考闭合诊断的输出为 scores/fresnel_blank_reference_closure.csv 和 scores/FRESNEL_BLANK_REFERENCE_DIAGNOSTIC.json。
- public_predictions/fresnel_material_maps.npz 只包含封存材料图，随 INDEX.json 对应实物与路线。默认不导出端口场。
- measured/offline/、measured/online/ 和 measured/scores/predicted_fields/ 保存本地重放数组。含原作者实测的复场、功率或可由两个数组恢复的空场。这三处归档不进入公开仓库。公开代码和说明提供从官方原件重建它们的入口。
