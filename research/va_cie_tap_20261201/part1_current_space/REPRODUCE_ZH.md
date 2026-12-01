# Part 1 复现

本轮工作目录为 .artifacts 下的 va_cie_tap_20261201/part1_current_space。公开复现包保留新合成的完整训练输入、离线材料与细网格独立端口场，以及历史合成的本轮变更后训练输入。实测仍由 Institut Fresnel 原件准备，包内有材料、训练预测、留出预测和误差，没有原始测量或真实留出复场。 [公开复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/va-cie-part1-20261201) · [实测原件与掩码](HELDOUT_REPRODUCE_ZH.md)

## 环境与训练入口

生产用 RTX 4060 Laptop GPU、PyTorch 2.6.0+cu124、NumPy/SciPy、单进程单数学库线程。生成器另用 CPU 与 CUDA。Matplotlib 负责科学图，Python Markdown 负责发布页。档案的生产更新模块随代码复制到 original/。已有研究工作区默认从父目录读原引擎，也可指定环境变量 VA_PART1_PARENT。

从本轮根目录执行。独立探针检查零剂量嵌入、锁定可见系数、原始 Hard 和历史 Soft 回放、复波数核解析自项及同一材料的原频复算。

~~~sh
python -B -m engine.verify_engine --device cuda --skip-online-archive
~~~

一个已登记的新合成观测的四格复算如下。诊断回执记录原频审计和轨迹，读取的只有训练输入。

~~~sh
python -B run_part1.py diagnostic replay_single --graph --dense-audit \
  --ids va1_hold_000__full10 \
  --arms hard_cie vl_hard_cie soft_cie vl_soft_cie
~~~

开发和新队列可从种子重新生成。生成过程在单独位置完成，输出的 online 用于反演，sealed 用于事后评分。128² 和 160² 细网格解均需通过每源原方程残差门，宽支撑使用保留原圆盘方程的 CPU LU 复算。保留已经通过的对象并重试原件时，命令不会重新生成已完成的读数。

~~~sh
python -B generate_cases.py development generated_dev --device cuda
python -B generate_cases.py primary generated_primary --device cuda
~~~

将两个 online 目录放进 inputs 的 development 与 primary，将 sealed 分别放进 sealed 的同名子目录。在已有上轮 supplement_online 的完整工作区，运行 prepare_archive.py 生成准确的历史训练子集和 ROSTER。旧的 56 个同网格历史观测只重新搭建 16² 逆算子，训练 $Y$、端口与噪声保留归档值。

公开包已含 ROSTER 和合成训练子集。从公开包起步，取得五份 Fresnel 官方原件后用便携入口加入 22 个实测观测。将外部复现所用的同一环境变量保留到离线评分。 [五份原件及来源](HELDOUT_REPRODUCE_ZH.md)

~~~sh
python -B -m fresnel_restore --raw-2001 /path/to/fresnel2001 \
  --raw-2005 /path/to/fresnel2005 --bundle inputs/archive --offline fresnel_offline
export VA_PART1_FRESNEL_RESTORED="$PWD/fresnel_offline"
python -B run_part1.py production production --graph --dense-audit
~~~

生产保存每臂的原频审计时间、原目标、19 份材料和物理电流、逐步开方系数变化、端口预测、终点和选点。任务的在线读取目录仅包含训练白名单。独立开发冻结的参数、剂量和速度对比见 FROZEN_CONTRACT.json。

## 封存后复核和评分

完成所有 1,664 条轨迹后才运行评分。独立复核以 NumPy/SciPy 从每份已存物理电流重算原状态、复端口、完整目标和选点。目标选点与墙钟前缀沿用实际生产计算时间，重放的墙钟另计。合成图按原材料和原端口给定参考。Fresnel 从固定材料重新求真正未见端口的复场，留出文件在评分进程中读取。

~~~sh
python -B audit/replay.py --run-dir production --out audit/production --workers 4
python -B score_part1.py --workers 4
python -B analyze_part1.py
python -B plot_phase.py
python -B figures_support.py all
~~~

完整工作区另可运行 data_audit.py 对照父研究原端口，并在封存后以 verify_fresnel_restore.py 逐数组核对原件恢复。便携包可以从已附的封存材料直接重评分。逐候选物理电流的全量复核使用重跑生成的 states/，也可通过已附的示例对指定观测复算。

结果表中的 full 为完整日程的原目标首优，terminal 为最后一次材料，prefix_four 为四个因果臂共同墙钟，prefix_eight 含两种 NIE、SOM、CSI。原训练拟合、留出误差和材料评分分开保留。公开包提供各观测的完整材料轨迹、生产回执、独立复核摘要和典型个案的物理电流。全量物理电流保存在本项目工作区，可按上述命令重新产生。 [完整协议](PROTOCOL_ZH.md) · [逐源原频复核](audit/README_ZH.md) · [引擎说明](engine/CONTRACT_ZH.md)
