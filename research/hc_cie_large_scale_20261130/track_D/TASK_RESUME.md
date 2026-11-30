# Track D 结果与恢复入口

[原请求](ORIGINAL_REQUEST.txt) · [待检验主张](PHYSICAL_CLAIMS_ZH.md) · [开分前反证设计](ASTRA_DESIGN_ZH.md) · [独立原数组复算](ASTRA_FINAL_ZH.md)

## D1 连续剂量

D1 的三臂为旧有效路由、统一连续虚损及同实现零剂量。原 332 个历史 ID 映射到 260 份物理观测，准确回填 72 个别名。正式新算在 XINAN 同一张 RTX 4060 完成 520/520，离线 996 行无缺。四公开样本两剂量的 CPU/CUDA 资格与早期精度失败同案保留。真实大网格分源掩码是预算中最慢的一段，正式队列未对场景分流。 [D1 中文报告](sub1_unified_operator/REPORT_D1_ZH.md) · [D1 冻结](sub1_unified_operator/FREEZE_D1_ZH.md) · [D1 配对分数](sub1_unified_operator/results/SCORES.csv)

96 物体的全图配对差为连续减旧 +1.041 [0.809, 1.291]，连续减零剂量 −0.021 [−0.102, 0.047]。旧路由原质量门为 36/96，两个统一端点均为 0/96。Austria 原门为 6/6、0/6、0/6。实测保留原分源掩码与独立复场，配平条件下两统一臂都停在零散射。适合把新剂量留下作同投影消融，当前共享投影的端点证据支持保留旧路由。 [逐物体增量](sub1_unified_operator/results/PAIRED_OBJECTS.csv) · [D1 完整复现](sub1_unified_operator/REPRODUCE_D1_ZH.md)

## D2 等端口阵列

二维 39 个材料强度、784 份训练观测、1,616 个原拟合和 48 个轻校正均结束。Mac/XINAN 按完整母物体分片并实际完成 628/988，零求解失败。Windows 首次缺 `threadpoolctl` 的回执留存。收到压缩包已解压并逐端点核验，重复中转包按清盘规则回收，正式数组和 Windows 全检查点仍可由 `transport.py` 重取。短预算交错全图两法都赢 12/12，长预算 Soft 的全图和留出均为 0/3。 [二维实际结果](sub2_interleaved_hardware/synthetic/RESULTS_ZH.md)

Fresnel 的 68 个 TM 扫描、544 个反演均结束。XINAN 49 整条件，Mac 19。预设旧八个频次另做 64 臂的同机 30 秒检查。Fresnel 四法的 10 秒配置等权平均获益，30 秒 SOM 在六个 2005 条件均变差。半球和柱面的 12 物体、48 个矢量 DDA 拟合均完成。合并两种表面后，螺旋的全图和独立复场改善 12/12，半峰体 IoU 增加 9/12。 [D2 中文报告](sub2_interleaved_hardware/REPORT_D2_ZH.md) · [实测报告](sub2_interleaved_hardware/fresnel/REPORT_FRESNEL_ZH.md) · [三维报告](sub2_interleaved_hardware/vector/REPORT_D2_VECTOR_ZH.md)

## 复现和复核

阴影与亏损等诊断只在封存后读取真值或未见通道。Neon 的隔离 CLI 第二轮已核验，实际读取旧源码、原暗室文件与一手文献。Astra 的独立复算保留和主报告用相同原数组的差异、边界和反例。

[全部复现](REPRODUCE_ZH.md) · [实付成本](COST_LEDGER_ZH.md) · [1300 观测视图登记](registry/OBSERVATIONS.csv) · [交付矩阵核对](DELIVERY_AUDIT.json) · [Neon 摘记](NEON_REVIEW_ZH.md)
