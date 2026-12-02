# P-CIE 复现与计费

从本轮目录运行。Mac 使用项目 `Gaussian/.venv_nn` 的 Python、NumPy、SciPy、PyTorch 和 Matplotlib。XINAN 使用此前的 RTX 4060、cuDSS 和支持复数的 PyTorch CUDA。原始任务、理论、观测 ID 和冻结 32²–60² 合同随目录保存。 [数据来源](DATA_SOURCES_ZH.md) · [理论](THEORY_PCIE_ZH.md) · [单频冻结合同](FROZEN_SINGLE.json) · [多频队列](GPU_PLAN.json)

## 原输入和隔离

四个单频队列共 208 条观测。用 `data/TRAINING_MANIFEST.json` 定位已封存训练复场。R13/R14 有 56 条使用已有 16² 逆算子的视图，测得带噪复场及端口按原档逐元素保留。原材料在 24² 参考网格上计分。Fresnel 2001 的四条平衡视图及 2005 的十二条平衡视图含去重双留出。2005 另六条原始视图保留独立源留出。Part 2 的合格共同 1λ 暖启动来自原 CUDA 封存，计入各路线预算。 [观测合同和来源](DATA_SOURCES_ZH.md) · [Part 1 原封存](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/va-cie-part1-20261201) · [Part 2 原封存](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/va-cie-tap-part2-20261201)

推理入口读取公开算子、训练复场、源掩码、公共实盒、初值和队列预算。原频全波审计完成后的训练目标负责在线选点。独立评分程序在预测封存后读取参考材料及留出复场。谱实验单独读取已知 Austria 固定材料，并另外测试解析材料。 [数据审计](data/OFFLINE_AUDIT.json)

## 固定材料及开发复算

在本轮目录载入项目已有 Python 环境。输入相对本轮目录解析，官方数据路径可通过 `PCIE_PROJECT_ROOT` 定位。CPU 计时指令设数学库单线程。

~~~sh
source ../../Gaussian/.venv_nn/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B pcie_verify.py
python -B pcie_spectrum.py
python -B pcie_fixed_current.py
python -B pcie_single.py --ids va1_dev_002__full10 va1_dev_003__half10 \
  --arms hard r0_state_hard r0_wood_hard soft r0_state_soft r0_wood_soft \
  --steps 45 --stride 15 --workers 2 --out replay/r0
python -B pcie_single.py --ids va1_dev_002__full10 va1_dev_003__half10 va1_dev_004__full10 va1_dev_005__half10 \
  --arms hard r1_state_hard r1_wood_hard r1_weight_hard soft r1_state_soft r1_wood_soft r1_weight_soft \
  --steps 70 --stride 14 --workers 4 --settings R1_SETTINGS.json --out replay/r1
python -B pcie_single.py --ids va1_dev_002__full10 va1_dev_003__half10 va1_dev_005__half10 \
  --arms hard r2_fd0_hard r2_fft0_hard r2_fd8_hard r2_fft8_hard \
  soft r2_fd0_soft r2_fft0_soft r2_fd8_soft r2_fft8_soft \
  --steps 70 --stride 14 --workers 3 --settings R2_SETTINGS.json --out replay/r2_fp64
~~~

独立固定材料参考在计时外求最优当前块目标。每步用真实原无损核与训练掩码计费，报告实际相对最优差与 E01 开方门两个不同事件。初版 R2 的 Fourier 相位默认单精度后转双精度，保留于 `development/r2`。当前源代码在计算相位前即采用目标精度，正式口径使用 `development/r2_fp64`。 [独立数值回执](verification/current_math_fp64.json)

## Mac 单频反演与实测

~~~sh
python -B pcie_campaign.py --queue austria historical p1 fresnel --workers 6 --out replay/online_single
python -B score_campaign.py --production replay/online_single --output replay/score_single
python -B pcie_cost.py --single replay/online_single --out replay/online_costs.csv
python -B pcie_tables.py --scoring replay/score_single --out replay/tables.md
python -B pcie_figures.py --scoring replay/score_single --predictions replay/online_single --output replay/figures
~~~

冻结的每对象顺序循环轮换，条件与各法按同设备和同预算配对。每阶段更新上限 300，原 Maxwell 以复双精度审计。固定日程收齐后再比较共同实付墙钟与共同更新数。实际开方门 (delta<10^{-3}) 的路线切换阶段；在固定日程无早过门时复用相同计算轨迹。SOM 的原补空间和 DBIM 的 Gauss–Newton 都独立记账。DBIM 的审计、切线与伴随开销从已保存分项计数复算。 [拟合、材料与留出评分](pcie_score.py) · [汇总计费](pcie_cost.py)

历史 R13/R14 宿主实盒修正对应 `dispatch/dbim_box_replay.py` 和 `DBIM_BOX_AMENDMENT.json`。锁定原预测后以九臂同预算复放，并独立重评分。Fresnel 粗方向用 `FROZEN_FRESNEL_COARSE.json` 复放同一批观测。Gram 可见和 Fourier 子集共用原生合成坐标，主方向仍遍历全空间。正式结果表同时追踪原完整 Gram 版本和新增粗方向费用。

## 受保护 GPU 上的多频反演

先读取 GPU 和保护进程状态。守门脚本需要两次空闲读数，获取原协同租约后复查。保护训练和当前作业各用自己的目录。传输包只有公开代码、训练端口及已支付的共同暖启。Windows 生产队列分别封存开发先导、6λ/96²、6λ/128² 与 8λ/128² 的双精度路线。

~~~sh
python3 -B dispatch/xinan_queue.py --probe
python3 -B dispatch/xinan_queue.py --plan GPU_PLAN.json
~~~

在 RTX 4060 上单独复现六波长一档，`PART2_FROZEN.json` 为先前 Part 2 合同的同一份内容。用 XINAN 原 cuDSS 环境，设置 `TRACK_A_CUDSS` 为已有库目录。

~~~sh
python -B pcie_multiband.py --data dataset_online --prefix-root warm_1lambda \
  --settings PART2_FROZEN.json --metric-settings R2_LARGE_SETTINGS.json --out pcie_6_96 \
  --cohort main --views 6:96 --schedules dense sparse --policy gate \
  --aux-dtype complex128 --device cuda --backend cudss --exclusive
~~~

在 Mac 对已收齐的预测生成封存并逐物体重算留源，替换下例视图参数可复算另两组网格。

~~~sh
python -B pcie_score_large.py seal --predictions large/6_96 --cohort main --views 6:96 \
  --frozen-contract GPU_PLAN.json --seal replay/large_6_96_seal.json
python -B pcie_score_large.py score --predictions large/6_96 --cohort main --views 6:96 \
  --frozen-contract GPU_PLAN.json --seal replay/large_6_96_seal.json \
  --common-wall --out replay/large_6_96
~~~

多频费用从 `run_wall_seconds` 和各频窗账本读取，包含统一的已付 1λ 前缀。FFT、LU、组内 RHS、离线复查列和端口小 Cholesky 分列。稀疏辅助方程只产生方向或构造缓存。外层原 Maxwell 审计和 DBIM 的原频正伴随仍照收费。提交前汇总空结果、未达门、超时、稀疏因子重建、受限大小触发的回退及可用的 GPU 占用回执。 [原 Part 2 方法和计时](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)
