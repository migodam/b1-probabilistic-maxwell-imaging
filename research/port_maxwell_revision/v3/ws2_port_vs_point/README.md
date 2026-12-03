# 紧凑阵列中点场与完整端口的比较

从[中文结论](RESULTS_ZH.md)和[论文小节](ws2_results.tex)进入。方法推导见[历史噪声尺度、端口回馈与材料敏感性](METHODS_ZH.md)。原四件材料的复算与新增双体、斜脊的 22 次比较同处本目录。

在 Inv_SLAM 根目录复现。当前保存的紧凑阵列材料预测齐全，重跑比较时会读取已完成的预测再评分。要复算整个估计过程，可把现有 `compact_results` 移到同目录新名称后重新运行。

```sh
ws2=.artifacts/port_maxwell_20261203/report_v3/ws2_port_vs_point
Gaussian/.venv_nn/bin/python -B "$ws2/audit_nominal_comparison.py"
Gaussian/.venv_nn/bin/python -B "$ws2/generate_compact_data.py"
Gaussian/.venv_nn/bin/python -B "$ws2/run_compact_comparison.py" --workers 2
Gaussian/.venv_nn/bin/python -B "$ws2/audit_compact_outputs.py"
Gaussian/.venv_nn/bin/python -B "$ws2/render_compact_comparison.py"
```

- [设计与数据权限](FROZEN_COMPACT_DESIGN_ZH.md)
- [原四件材料波差、导纳变换和局部偏差的独立复算](nominal_independent_audit.json)
- [350 MHz 拟合波](compact_data/fit_observations.npz) · [425 MHz 留出波](compact_data/frequency_holdout.npz) · [材料和无噪波](compact_data/truth_scoring.npz)
- [独立细网正演误差](compact_data/forward_diagnostics.json) · [逐条件材料和波结果](compact_results/comparison.json) · [评分复算](compact_results/score_audit.json)
- [双栏 PDF](compact_model_comparison.pdf) · [600 DPI PNG](compact_model_comparison.png) · [英文图注](ws2_figure.tex)

估计程序只读取 350 MHz 拟合波和方法规定的模型参数。所有预测存盘后，评分程序读取 425 MHz 及真材料。开域和 PEC 使用同一噪声实现进行配对。实际设备响应与封闭腔体不在此次仿真之内。
