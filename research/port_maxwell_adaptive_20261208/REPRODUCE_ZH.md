# 数据、代码与复算

本轮复算包在同一项目的 Release。解包后从包根执行。需要 Python 3.13、NumPy、SciPy 和 Matplotlib。CPU 默认双精度。可将以下命令的 python3 替换为工作区现有的 Gaussian/.venv_nn/bin/python。

## 复算已封存结果

目录 .artifacts/port_maxwell_adaptive_20261208 包含合法采集、封存端口、盲拟合候选、两套参考网格复阻抗、独立复波及分数。score.py 在所有 264 个拟合结果存在时才打开留出。已算出的评分文件会复用。重算图表与两档噪声统计可直接使用这些原数组。

    study=research/port_maxwell_adaptive_20261208
    python3 "$study/score.py" --workers 4
    python3 "$study/summarize.py"
    python3 "$study/verify_theory.py"
    python3 "$study/circuit_study.py"
    python3 "$study/resonant.py"

证据中的绝对复波以归一化功率波为单位。cases.csv 逐条记录实际 RMS，sigma_rms 用生成阶段封存的单通道复 RMS 除。电路压力试验重复不是独立材料。两维训练频率都是 0.88、1.00 倍中心频率。独立第三频率为 1.12。合法包不含该频率目标、防止泄露的原始遮罩外波或材料真值；可重现的连续真材料函数仅被参考生成与评分调用。

## 从连续几何重新获取和反演

已有采集文件按名称复用。要重新生成，给各命令提供相同、独立的 --run 目录。只保存已通过原方程残差检查的全波块。下面默认使用配对运行的迭代上限和时间预算。

    study=research/port_maxwell_adaptive_20261208
    work=.artifacts/port_maxwell_adaptive_reproduction
    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
    python3 "$study/reference.py" --run "$work" --dimension 2
    python3 "$study/reference.py" --run "$work" --dimension 2 --refined
    python3 "$study/reference.py" --run "$work" --dimension 3
    python3 "$study/reference.py" --run "$work" --dimension 3 --refined
    python3 "$study/acquire.py" --run "$work" --dimension 2
    python3 "$study/acquire.py" --run "$work" --dimension 3
    python3 "$study/fit.py" --run "$work" --dimension 2 --workers 2
    python3 "$study/fit.py" --run "$work" --dimension 3 --grids 16 --workers 2
    python3 "$study/fit.py" --run "$work" --dimension 3 --grids 24 --workers 3
    python3 "$study/score.py" --run "$work" --workers 4
    python3 "$study/summarize.py" --run "$work"

待 score 完成后再读图。每个 .npz 的 report 内含已付材料试步、全波频率块数、原态残差、停止理由、独立端口、第三频率和连续介电材料得分。程序调用的小矩阵 GLS 与格林符号源文件一并入包，来源分别是 2026-12-06 支路反演和矢量 Port–Maxwell 先导。没有引入真实受限实测或训练标签。

[理论](theory.html) · [实验规程](protocol.html) · [全波结果](evidence/results.html) · [主报告](index.html)
