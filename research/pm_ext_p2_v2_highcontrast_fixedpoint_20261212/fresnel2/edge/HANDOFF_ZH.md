# 二次实测后续　独立保边探索的复算

[登记](FREEZE_ZH.md) · [报告](REPORT_ZH.md) · [前一轮总交接](../HANDOFF_ZH.md)

## 适用范围

此批次的提问发生在前一轮相同两件实物的几何和 TP 已曝光之后，历史知识影响了提问。正式研究程序无权读取这些信息。代码只把官方处理的 13 频训练 PP、预先独立标定和空预测键交给专属计算环境。逐件重新估计尺度与支撑，线上不从任一历史数组取初值。选择规则与读取历史分数的离线阶段分离。本批的每个训练进程都从空气开始。

在项目根目录运行。公开部分只使用 Python、NumPy 和 Matplotlib，绘图复用上级目录 figures2.py 和 selection.py。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
src=research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel2/edge
python "$src/anchor.py"
python "$src/public_edge.py"
python "$src/tables_edge.py"
python "$src/figures_edge.py"
```

[公开验算](public_edge.py) 会从公开的训练暖材料、三步校准材料和终点重算占据、幅度、权重、先验能量、受理、材料误差、切面和频率合并误差。原实测复波不在公开包内，无法从图或汇总表核实到原始通道。

## 本次资源与恢复

独立 T4 申请三次均未分配。经原计算组确认完成、取回且不再使用，于新加坡时间 2026 年 12 月 12 日 21 时 06 分 36 秒接手本轮已有的独占 L4。仅在本组新目录解包。首次控制台连接超时，专属内核重启后仍未创建本组目录，通过官方 CLI 为该内核重新建立 Jupyter 客户端会话后恢复。启动前检查日志和目录，避免重复计算。未将其他作业或连接等待计入本组求解。正式环境为 NVIDIA L4 23,034 MiB、驱动 580.82.07、Python 3.13.18、CuPy 14.0.1 和 NumPy 2.4.6。正式运行按 [进程收据](evidence/processes.csv) 与 [训练时钟](evidence/clock.csv) 独立记录。

## 私有重放

保留 [前一轮总交接](../HANDOFF_ZH.md) 的合法数据源和基础依赖，以及本轮上一级的 packet2.py、prior2.py、probe.py、verify2.py、receive.py、selection.py、evidence/summary.csv 和 evidence/history.csv。此处仅后两张表参与训练结束后的历史对照。[版本清单](evidence/provenance.json) 锁定全部 GPU 输入及代码。复跑须用对应项目的独立副本和空的本轮私有结果路径，避免与封存记录混用。

```sh
python "$src/packet_edge.py"
```

打包器继承处理视图及哈希白名单。私有包 edge.zip 写入 `.artifacts/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel2/edge/`。它含有训练 PP，限用户有权使用的私有环境，不得发布。仅在专属 GPU 上的新建空目录解压。需要 CUDA、CuPy、cuFFT、NumPy、SciPy 和 nvidia-smi。以下命令只在该环境运行。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u edge.py > edgeRun.log 2>&1
```

串行运行两件四臂，每臂独立进程。训练候选按各自参数文件和完整性哈希封存。两件四臂均完成后，才以预定检查点材料统一读出所有频率。进程启动和归档在日志中另列。机器热状态可能改变墙钟截止处的可达点。未封存任务按相同入口恢复，不得按离线结果换参数或换臂。

取回计算端 official 目录和 edgeRun.log，写回本轮私有结果路径。采用已获授权的 Colab CLI 时可以直接下载本人的封存归档。确保本地的配置、会话名和远端目录对应同一个专属作业。

```sh
python "$src/pull_edge.py" readout_target-01 readout_target-03 receipts \
  --session "$SESSION" --config "$PRIVATE_CONFIG" --folder "$REMOTE_FOLDER" --log
python "$src/score_edge.py" status
python "$src/score_edge.py" check
python "$src/score_edge.py" score
python "$src/public_edge.py"
python "$src/tables_edge.py"
python "$src/figures_edge.py"
```

status 只核验已归档训练。check 对全部训练、候选目标、列残差、硬件时间、仪器映射、封存预测键和所选材料做无标签复核。score 在完整检查后才读取本地留出与标称几何。原始候选位于私有结果树 official 中的 sealed.npz，原始物理、仅增益和完整仪器预测在各自 prediction.npz。公开只保留脚本、中文文档、图件和 evidence 的 CSV、JSON、tables_zh.md、materials.npz，不含测量、单通道预测或凭证。
