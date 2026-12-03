# 实验和稿件复现

公开 [源码与数据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-revision) 收录稿件、可执行实验代码、逐臂统计及部分复波。完整逐步数组和作为输入的原始 W2/W3 档案由本地复现路径定位。

从 Inv_SLAM 根目录执行。旧 V3、W1/W2/W3 和统一稿作为只读源。现有实付时间的复算由新环境另记。

    work_dir=.artifacts/port_maxwell_20261203/report_revision
    study_py=Gaussian/.venv_nn/bin/python
    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$study_py" -B "$work_dir/rf/run_rf_reference_planes.py"
    "$study_py" -B "$work_dir/learning/run_learning_review.py" --jobs 2
    "$study_py" -B "$work_dir/learning/audit_learning_interfaces.py"
    "$study_py" -B "$work_dir/learning/run_port_learners.py" --device mps
    "$study_py" -B "$work_dir/make_report_tables.py"
    "$study_py" -B "$work_dir/render_revision_figures.py"
    (cd "$work_dir" && tectonic port_maxwell_active_calibration_report.tex)

学习入口支持 --device auto。PyTorch、硬件和并行度变化会改变实付耗时及部分优化细节。当前数字以保存的权重、数组与指标为准。复算 Fisher、背景和强非线性请使用下列分项入口。

| 试验 | 源码和合同 | 原始记录 |
|---|---|---|
| 共节点复频率板、旁路及混合插入 | RF 生成 · 冻结条件 | [150 条记录](rf/rf_reference_planes.json) · 复矩阵 |
| W2 四件 Fisher 与七态归因 | 逐命令复现 · 因果合同 | [128 条索引](fisher/metrics.csv) · [主 28 臂](fisher/main_results.json) · 运输 · 色散。原始端点在同目录 online 与 scored。 |
| 背景模型和传统双因素 | 复现入口 · 冻结合同 | 失配 · 双因素 · 重算。逐臂 JSON 指向原数组。 |
| 强非线性 | 生成、拟合、评分、出图 · 冻结合同 | 前向 · 臂索引 · 独立复核。输入、留出与真值在 data，原提交在 submissions。 |
| W3 分数复核、长 TSOM、固定特征失配 | 配对复现 · 特征/标签审计 | 旧 2,800 行 · 新 456 臂 · 成像数组 · 特征扰动 |
| Port-DCS/ICLM/MCSM | 冻结设计 · 训练评分 | [训练收据](learning/port_learners/training_receipt.json) · [初值及精修 864 行](learning/port_learners/metrics.json) · 预测数组 |

W2 复用 data_v2 内的 pm2_001__nom 至 pm2_004__nom 观测。350 MHz 用于估计，425 MHz 正式评分默认不使用该频率的原始背景。Oracle、额外量测及替代传播的诊断按记录标识。W3 复用 training_observations.npz 和 ood_reconstructions.npz，8 个拟合与 4 个独立留出端口是不同的物理配置。旧 8 端口多频图的精修图为原调色板量化网格，三个原表指标直接来自封存 JSON。原图复算边界
