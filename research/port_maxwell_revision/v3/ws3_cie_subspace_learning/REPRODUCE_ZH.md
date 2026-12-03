# 复现 V3 的子空间与学习诊断

代码和结果均在本目录。在仓库根目录运行以下命令。上一轮的细网观测、粗网重建和学习权重直接读取，原始数组保留。

    ws3=.artifacts/port_maxwell_20261203/report_v3/ws3_cie_subspace_learning
    py=Gaussian/.venv_nn/bin/python
    "$py" -B "$ws3/run_ws3_subspace.py" projection
    "$py" -B "$ws3/run_ws3_subspace.py" beta
    "$py" -B "$ws3/run_ws3_subspace.py" fit --workers 2
    "$py" -B "$ws3/run_ws3_subspace.py" fit-no-tv --workers 1
    "$py" -B "$ws3/run_ws3_subspace.py" score
    "$py" -B "$ws3/replay_learning_residuals.py" --workers 2
    "$py" -B "$ws3/render_ws3_subspace.py"

CIE 和子空间候选写入本目录的 [拟合保存目录](subspace_submissions/)，独立计分及附加重算分别写入 [重建](subspace_reconstructions/) 和 [逐例结果](ws3_subspace_inverse.json)。学习复算保存每条观测的七种可能的复波残差分量，分量次序在 [数值索引](ws3_learning_residual_audit.json) 里。

首次学习复算完成了 152 条数组写入和实验断言，汇总时遇到 NumPy 整数序列化。恢复入口用已保存波数组重建匹配网格数值，八条跨网格另重算优化状态以附上局部上下界。重跑主入口可从头重现并一次写出汇总。
