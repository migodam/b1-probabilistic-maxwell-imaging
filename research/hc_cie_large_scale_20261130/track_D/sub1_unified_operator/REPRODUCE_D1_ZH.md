# D1 复现及中断恢复

[冻结方案](FREEZE_D1_ZH.md)和[逐观测合同](OBSERVATION_LEDGER.csv)列出 332 个 ID。主队列只算 260 个不同数组。旧对照依确切 ID 取上一轮结果和输出材料。Fresnel 原始读数继续按上一轮数据合同从原发布渠道取得。

下列命令从 Inv_SLAM 根目录运行。Mac 使用现有 `Gaussian/.venv_nn`。Python、PyTorch、SciPy、NumPy、Matplotlib 为依赖。XINAN 的 `run_xinan.cmd` 走同一脚本，以既有 `supplement_online` 为唯一数据输入。把以下源模块和本目录的 `run_d1.py`、`unified.py` 置于同一台架目录即可从线上封装反演。模块为旧工程的 `campaign_inputs.py`、`gpu_solver.py`、`physics_avl_cie.py`、`repair_dr.py`、`repair_physics.py`、`cuda_loop.py`。通用运行路径也接受 `D1_STAGE_CODE` 指定旧源目录。

```sh
stage1=.artifacts/hc_cie_tap_campaign_20261130
d1=.artifacts/hc_cie_large_scale_20261130/track_D/sub1_unified_operator
Gaussian/.venv_nn/bin/python -B "$d1/inventory.py"
Gaussian/.venv_nn/bin/python -B "$d1/verify_projection.py"
Gaussian/.venv_nn/bin/python -B "$d1/diagnose_masks.py"
Gaussian/.venv_nn/bin/python -B "$d1/qualify_device.py" --bundle "$stage1/supplement_online" --out "$d1/qualification/PROXIMAL_CPU.json" --device cpu
python -B "$d1/qualify_device.py" --bundle "$stage1/supplement_online" --out "$d1/qualification/PROXIMAL_CUDA.json" --device cuda
python -B "$d1/run_d1.py" --bundle "$stage1/supplement_online" --out "$d1/predictions_cuda"
Gaussian/.venv_nn/bin/python -B "$d1/score_d1.py" --workers 2
Gaussian/.venv_nn/bin/python -B "$d1/render_d1.py"
```

默认三阶段各 100 次，原频审计每 50 次，CUDA 复数单精度，原频状态按旧求解器精度复核。并行只有离线逐案评分。末点与最小原频目标选点独立保存。每条预测的 NPZ 原子换位后才写带参数的 JSON 封存。用相同命令恢复时，已封存臂直接跳过，失败保留并可重试。恢复缺件可指定逗号分隔的 `--ids`，最终评分需要完整主队列的 `RUN_RECEIPT.json`。局部资格试运行必须使用独立输出子目录。

同机原指标来自历史 XINAN 回执，队列并发度和实际精度记录在逐观测表。新输出的 `e2e_wall_s` 含预测写盘，`input_wall_s` 是两臂共享输入计费，`wall_s` 与 `CPU_s` 从设备上下文构造和剂量诊断到全部本轮原频审核及材料返回。GPU 流区间含等待。计时不把离线真值和留出评分包含在反演中。代码保留阶段算子搭建、每步投影及物理审核费用。

当前 XINAN 的首个便携启动错误日志和修正前的预跑数据保存在任务目录，移出正式评分路径。主队列工作目录为 `D:\AI\HC_CIE_TRACK_D1`。监控 `d1_cuda.log`，只在 `predictions_cuda/RUN_RECEIPT.json` 与 `d1_exit.txt` 均出现时才取回结果。本目录的 `pull_d1.py` 接受机主使用的远端账户及已有 SSH 身份文件路径。脚本将正式与预跑的证据一并带回到本外置盘，没有传输任何真值或留出数据。

CUDA 公开资格在正式反演前完成。命令 `python -B qualify_device.py --bundle <public-bundle> --out PROXIMAL_CUDA.json --device cuda`。本地资格改用 `--device cpu`，两者都只读取同一套线上数组。归档中的 preclip、gram 及资格 SVD 文件用于追溯数值修复。

旧臂直接复核 [先判 DR 的路由](../../../hc_cie_tap_campaign_20261130/repair_dr.py)、[剩余 CIE 的可见性和剂量上限](../../../hc_cie_tap_campaign_20261130/physics_avl_cie.py)、[实际评分总账](../../../hc_cie_tap_campaign_20261130/all_results.csv)和[阶段 1 闸门](../../../hc_cie_tap_campaign_20261130/results/repair06_stage1_gate.json)。原始有噪数据、72 个原样别名及派生姿态来源见[原输入目录](../../../hc_cie_tap_campaign_20261130/INPUTS_ZH.md)。工作区里不同来源的同名方法不能替换本轮指定的实付旧分支预测。
