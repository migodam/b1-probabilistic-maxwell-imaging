# 复现与交接

本轮物理验收直接比较固定强球的八模加载原波，噪声尺度 \(2\times10^{-4}\)。盲体组每次评分用独立的 10 个复通道。三维测试是理想校准参考面，TE 测试是独立自由空间接收。发表结论限于相应仿真口径。

## 正演和理论

在项目根或复现包解压后的根目录运行。使用 Python 3.13、NumPy、SciPy（含 `sph_harm_y`）、Matplotlib。理论表可在原 OED 环境运行。跑同一材料的消融时，保持 CPU 线程固定。

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=research/maxwell_interface_rank_20261208
local_run=.artifacts/maxwell_interface_rank_20261208
Gaussian/.venv_nn/bin/python "$study/trace_gate.py" "$local_run/trace_gate_grid"
Gaussian/.venv_nn/bin/python "$study/trace_audit.py" "$local_run/trace_nonsphere_development.json"
Gaussian/.venv_nn/bin/python "$local_run/astra_witness.py"
Gaussian/.venv_nn/bin/python "$local_run/astra_trace_defect.py"
Gaussian/.venv_nn/bin/python "$local_run/astra_volume_budget.py"
```

更换运行环境时可把前面的解释器路径改为自己的 Python。体相符号、近区积分、原波百分比和代数保留在[体素复现页](bulk_REPORT_ZH.md)。通过球门的共同界面迹只在 Q2 水平集母胞上确定几何；全局场空间为匹配的分域 Maxwell 模态。

## 独立盲体

三维初始生产计划采用最多 25 次单图函数调用，旧体素在当前并发上完成速度不够，保留已完成的拟合端点和首次停机日志。随后使用同方程支撑域直接求解、残差核验和 120 秒总预算。两条先完结的球迹端点在这一预算内，保留其原始轨迹。运算环境随实际 CPU 并发变化，单状态速度比较另外有公开球的交错配对。

```bash
study=research/maxwell_interface_rank_20261208
Gaussian/.venv_nn/bin/python "$study/vector_data.py" design
Gaussian/.venv_nn/bin/python "$study/vector_data.py" generate
Gaussian/.venv_nn/bin/python "$study/vector_fit.py" --jobs 5 --wall 120 --direct
Gaussian/.venv_nn/bin/python "$study/vector_score.py" --jobs 4 --independent
```

二维请用[独立 TE 合同](te_FREEZE_ZH.md)与[TE 逐体结果](te_REPORT_ZH.md)中的入口。三维复算由 `vector_legal` 读合法端口，不读 `vector_sealed`。全部端点封存后，评分独立生成真值和预测的重解原波，给材料误差、噪声预算和独立参考收敛差。两个三维非球用独立笛卡尔电／磁偶极参考，球和分层连续介质各用独立径向参考。共享迹原前向与高阶重解的差，和真值参考两阶之间的差都保留。阶次差是算法诊断，仍需结合残差与稳定性判断。

两套盲分支在完成评分前均未按留出数据调参。复现包保留人工生成器种子、估计状态、原始观测、已付计数和材料切片。复现本轮无需重新训练模型。
