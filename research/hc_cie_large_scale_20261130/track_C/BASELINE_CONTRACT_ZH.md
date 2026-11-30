# Track C 基线和评分合同

在相同标量 TM 训练端口、原频状态求解及公开目标下，检验学习方法能否改善长预算基线的材料恢复和 Fresnel 的独立端口预测。公开材料图和既有失败是暴露记录。新的预测冻结前可读取旧结果回执和公开输入，不打开目标材料数组或未见端口复值。

## 固定观察

| 组别 | 观测数 | 计数单位与来源 |
| --- | ---: | --- |
| R13 fresh48 | 48 | `r13_fresh_0000` 至 `0047`，各件原视图 |
| R14 independent24 | 24 | `r14_new_0000` 至 `0023`，各件原视图 |
| SRAP Main24 | 72 | 24 件原满环及半环。001、002、003、004、007、010 另有 PW120、线源弧阵、线源对侧和线源同侧 |
| Austria | 6 | TAP Stage 1 的六个条件，共用一个几何模板 |
| Fresnel 2001 配平 | 4 | 两件实物、各连续和交错布局 |
| Fresnel 2005 原档 | 6 | Twin、Int、Ext 三件实物。真实源留出同时报告有向和删除反向训练边的结果 |
| Fresnel 2005 配平 | 12 | 同三件实物，两频率、两个布局。真实源和接收留出都按封存的互易去重掩膜计算 |

原档共 172 条观测。96 个历史独立合成材料由 R13、R14、SRAP 组成。Fresnel 的 22 条观测对应五件实物，按实物统计。原档六条 2005 观测已使用所选训练源的全部合法接收值，因此无独立接收留出，CSV 明示 `unavailable_archive_contract`。16 条配平观测支持两类真实留出。2001 的发收半径不同，沿用有向边定义。

缺测诊断为 `s2d_{001,002,003,004,007,010}__pw360_random_missing_seed20261130`，六视图取自已有的满环轴。每个入射独立删除 20 个接收中的四个，使用 NumPy `SeedSequence([20261130, number])`，其余原带噪复数逐元素保留。噪声球半径按可见通道数比的平方根缩放。已验证每列 16 条有效通道、掩膜外真零及保留值一致，无需读取真材料或生成新测量。七种阵列各有这六件的完整配对分母。六件均属于 Main24，也已计入 96 个历史材料，汇总时按材料配对。`--suite all` 是冻结的 178 条观测，`--suite archive` 为 172 条原档。

## 求解与计时

| 方法 ID | 实际固定实现 |
| --- | --- |
| `soft_cie` | TAP `physics_avl_cie.run_timed`，三段各 300 步，步幅 50 材料审计，共 900 步 |
| `avl_repaired` | TAP Stage 1 repair06 `repair_dr.run_unified_timed`。低电尺寸 300 步 DR，其余依据既定的公开资格路由执行 CIE，调用传入每段基准预算 300。记录实际步数和路由回退 |
| `avl_cie_net` | TAP `cascade_unet.run_learned_timed`，冻结 237,826 参数权重，60 步物理短骨架，中段及末段各至多 12 步无损校正。交付选择按训练端口的原 Maxwell 审计。保存短物理、两次网络提案、中段、末段及交付 |

三个臂使用同一个公开 `Case`。盒、先验、原核和训练观测掩膜采用 TAP 合同。历史算法各自保留既定初值，其中 Soft-CIE 用裁剪零材料，历史 DR 使用归档公开 `m_init`。`avl_repaired` 和旧网固定 γ=10。`torch_cpu` 及 `cuda_graph` 均使用复单精度路径，原频审计可重试双精度。只在同机同后端内比较。Mac 现有 Torch 的 CUDA 不可用，历史算子入口支持 Mac CPU。已有 MPS 运行库不作为 CUDA 计时来源。

每次运行按观测顺序轮转方法，单进程顺序求解。`--ids` 给定一条观测即可单件串行计时；新目录配不同 `--order-offset` 可轮换首个方法。回执保存输入读取、核心、端到端、设备启动、CUDA event、峰值设备内存、物理计数和顺序。完整活动进程墙钟可在命令外使用系统 `time` 计量。缓存结果不计作新计时。

首轮质量使用 XINAN RTX 4060 的独立 Track C 运行目录 `D:/AI/HC_CIE_LARGE_TRACK_C_20261130`，调用 `run_baseline_quality.py`，一个 CUDA 进程执行全部 534 条基线预测。`BASELINE_STATUS.json` 记录进程、实际容量、失败和返收。该轮允许其他 GPU 科研作业，墙钟仅用于成本记录。用于提速门槛的 Fresnel 复算待同一 CUDA 设备空闲，三条基线和新方法按逐件轮转顺序共用设备、精度、测量与原频审计。计时包括公开输入读取、状态建立、网络权重和推理、原频校正、守门和实际回退。若计时重放的材料或选点与封存预测不同，两轮回执分别保留。

本地已验收原 178 条观测的 534 组输出和 side36 配对的 48 组输出，均无数值运行失败。两个批次进程墙钟分别为 2083.13 和 309.57 秒。side36 独立保存 16 件的三条基线，另核对各件的原带噪观测、掩膜及收发编号与 side24 逐元素一致。详见 `BASELINE_QUALITY_LEDGER.json` 和 `BASELINE_GRID36_LEDGER.json`。正式离线评分等待新方法及基线一同封存。

## 接口和复现

`eval_inputs.load_public(obs_id, bundle=None)` 返回只读数值数组的 TAP `Case`，包括 `B,S,Y,mask,centers,shape,k0,radius,m_init,source_ids,receiver_ids`、原卷积核及公共噪声合同。载入器使用原 `supplement_online` 便携包或它的独立运行副本。公开清单逐件登记观测来源、网格尺寸、盒、源及接收编号、逐源有效通道数与数据球。已删除生成种子和归档路径等无关在线元数据。方法不得用 `case.id` 中的历史命名推断真材料或做挑选。

`baseline_eval.save_prediction(directory, key, arm, backend, case, output, timing, additional=None)` 与新方法共用。主数组 `material` 必须为有限实盒内材料。`output` 提供原 Maxwell 审计 `phi`、`train_res` 及选点的 `selected_audit_qualified`，也可提供记录同一 `phi` 的 `audits`。结果中的 NumPy 数组按原字段保存。回执记录完整输入结构、输出字段、版本和选择资格。所有计划比较的预测须联合封存。独立 `score` 命令先查验全部预测的文件时间、大小、回执、形状和材料范围，随后才加载材料真值或实际端口。可用 `--arms soft_cie,avl_repaired,avl_cie_net,新方法ID` 联合封存。

以下命令从本目录运行。`HC_CIE_TAP_ROOT` 可指向另机传输的 TAP 源码、便携公开包和原冻结权重。远端求解包只需在线文件，留出真实数据留在评分端。

```sh
python -B eval_inputs.py --suite all --manifest PUBLIC_MANIFEST.json
python -B baseline_eval.py solve --manifest PUBLIC_MANIFEST.json --out baselines_cpu \
  --backend torch_cpu --ids austria_eps4_400MHz --fail-fast
```

新网络权重冻结、XINAN 空闲后，用 `time_fresnel.py` 串行轮转三条历史基线和两个冻结网络，覆盖原定 22 条实测及两次重复。该过程只读取训练端口和已冻结权重，保留本次预测用于核对选点。原始质量预测仍在各自目录。

```sh
python -B time_fresnel.py --manifest PUBLIC_MANIFEST.json \
  --weights <frozen-directory> --output timing_fresnel_cuda
```

完整批次由同一公开清单选择。封存与评分要求 `--ids` 或 `--suite`、`--arms`、`--backend` 和输入预测目录完全一致。

```sh
python -B baseline_eval.py seal --manifest PUBLIC_MANIFEST.json --out predictions_cpu \
  --backend torch_cpu --arms soft_cie,avl_repaired,avl_cie_net,new_arm --seal PREDICTION_SEAL.json
python -B baseline_eval.py score --manifest PUBLIC_MANIFEST.json --out predictions_cpu \
  --backend torch_cpu --arms soft_cie,avl_repaired,avl_cie_net,new_arm \
  --seal PREDICTION_SEAL.json --scores offline/scores.csv
```

合成评分继承 TAP 原分区 L2、IoU、高质量与失控规则，按 96 个材料或 Austria 单模板展示。实测以完整复数端口误差为主，保存离线原频状态残差、端口数、两类预测数组及掩膜。旧网中间图保留同口径离线评分。既有 Stage 2 交付退回短物理、实测退步等结果继续保留作旧证据，各方法本轮计时来自本轮实际运算。
