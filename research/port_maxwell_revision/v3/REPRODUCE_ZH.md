# 数据、代码与复现

在研究工作区使用附带的原始观测。新数据将 350 MHz 拟合波、425 MHz 留出波与真实材料分别存放。估计和评分分步运行。已知仪器对照的真实射频网络单独提供。

| 比较 | 代码与说明 | 结果 |
|---|---|---|
| 四件参考材料的固定 GLS、更新策略及 Fig. 9 | [汇总脚本](restore_first_tables.py) · [配图脚本](restore_reference_figures.py) | W2 原始结果与上一稿射频更新数据见[输入清单](workflow_inputs.json)。逐件数值由同一待测材料的观测与原始预测复算。 |
| 强散射的六种射频处理和四种反演 | [校准与统计分析](ws1_gls_confounding_passivity/README_ZH.md) | [192 条逐条件结果](ws1_gls_confounding_passivity/ws1_table_viii_fixed_gls.csv) · [八工况共同初值](ws1_gls_confounding_passivity/table_viii_full_matched_results.csv) · [同初值逐项统计](ws1_gls_confounding_passivity/MATCHED_EXTENSION_RESULTS_ZH.md) |
| 无源网络拟合和跨频外推 | [物理网络参数化](ws1_gls_confounding_passivity/fit_physical_rf.py) | [逐材料预测](ws1_gls_confounding_passivity/physical_rf_model_results.json) · [正实 RLC 运输](ws1_gls_confounding_passivity/passive_gls_continuation_results.json) |
| 紧凑阵列、空场归一化、反馈或传播省略 | [紧凑阵列复现](ws2_port_vs_point/README.md) | [22 次估计的材料与独立波](ws2_port_vs_point/compact_results/comparison.json) · [评分复算](ws2_port_vs_point/compact_results/score_audit.json) |
| 真电流投影、状态变换、子空间和学习 | [子空间和学习复现](ws3_cie_subspace_learning/REPRODUCE_ZH.md) | [84 次反演](ws3_cie_subspace_learning/ws3_subspace_inverse.json) · [152 条观测复算](ws3_cie_subspace_learning/ws3_learning_residual_audit.json) |
| PCB 端口规模、标签、噪声、损耗 | [电路数值入口](ws4_envelope_and_audit/ws4_run_analysis.py) | [同阻值控制与尺寸和噪声](ws4_envelope_and_audit/ws4_n64_scaling_and_envelope.json) · [同基底符号对照](ws4_envelope_and_audit/label_sign_comparison.json) |

从本轮目录重绘修改的配图、生成主表并编译报告。

    ../../../Gaussian/.venv_nn/bin/python -B render_calibration_figures.py
    ../../../Gaussian/.venv_nn/bin/python -B render_figures.py
    ../../../Gaussian/.venv_nn/bin/python -B restore_reference_figures.py
    ../../../Gaussian/.venv_nn/bin/python -B ws1_gls_confounding_passivity/render_rf_estimation_comparison.py
    ../../../Gaussian/.venv_nn/bin/python -B ws2_port_vs_point/render_calibration_and_port_models.py
    python3 -B restore_first_tables.py
    python3 -B make_tables.py
    python3 -B compile_v3.py

[八端口全频段成像图](figures/broadband_imaging.pdf)及[互易环桥比较图](figures/reciprocal_calibration.pdf)随附。

最后一步在编译前检查正文、图内文字和中文交付的术语，再检查 PDF 文本与排版日志。报告源文件在本目录和 manuscript/。如只需要编译已附的报告与图表，进入解包目录执行上面最后一行即可。复算已保存的旧观测时，依赖位置见 [输入清单](workflow_inputs.json)。新原始波、材料预测和评分数组随本轮数据包保存。历史输入沿用声明的研究工作区路径。
