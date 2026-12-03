# 复现 Phase 1C

从研究仓库根目录运行，使用现有 Python 环境。输入为父研究 tm_scattering_pathology_20261202 中的公开测量、离线材料与实际 CIE 保存轨迹，物理算子由父研究的 physics.py 提供。进程单线程，结果写入本轮目录。

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    phase1c=research/laplacian_som_decisive_20261203/phase1c
    Gaussian/.venv_nn/bin/python "$phase1c/run.py" --output "$phase1c/results"
    Gaussian/.venv_nn/bin/python "$phase1c/run.py" --output "$phase1c/results_total" --methods global_gmres_total
    Gaussian/.venv_nn/bin/python "$phase1c/run.py" --output "$phase1c/results_exact" --methods exact_schur --views weak_dual__full closed_shell__half --snapshots 50 truth
    Gaussian/.venv_nn/bin/python "$phase1c/summarize.py"

metrics.csv 保存观测 ID、快照、误差、费用和更新后复算。各 spectra 目录保存谱、沿参考方向的误差、原材料与更新。fd.csv 保存有限差分参数、解析导数范数及两步幅误差。主对照与成本补充分别保存。绝对时间随机器运行负载改变。
