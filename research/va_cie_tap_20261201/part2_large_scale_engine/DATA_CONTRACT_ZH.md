# Part 2 多频观测与独立评分

要检验的物理主张是，同一高对比材料从 1λ 起步，密级接力能否稳定恢复 6λ 或 8λ 的材料细节，以及虚拟吸收是否改善三频大跳下的恢复。两条路径共享 1λ 和对应末频的逐端口同一带噪复数组，具备实际跨网格误差。Track A 的 2λ–3λ 起步观测缺少同物体 1λ，也缺少大部分路径所需的 3λ 和 4λ，因此仅靠这些观测无法识别低频起点或频率步长的作用。

## 队列与频带

| 末频 | 独立材料 | 反演网格 | 密级 | 三频 |
|---:|---:|---|---|---|
| 6λ | 12 | 96²、128²，每件共用同一观测 | 1、2、4、6 | 1、3、6 |
| 8λ | 12 | 128² | 1、2、4、6、8 | 1、3、8 |

两组共 24 件不同材料，两个网格的 6λ 结果仍按同 12 件配对。每组多环、类 Austria、内凹腔体和非均匀团簇各三件。几何生成沿用 Track A 的 large_data.make_material，Part 2 扩展采集并记录原先曝光。

- 6λ 使用历史 Track A 主序号 0、1、3、6，以及新增 12–19。8λ 使用历史序号 5、8、10，以及新增 20–27 和 31。历史对象按原先固定的峰值规则取全部合法七件，每件只参加一个末频，按形状族平衡分组。几何选择未用历史或本轮成像误差。
- 七件历史对象已有 Track A 逆解与材料评分。17 件新增对象此前没有进入 Track A。混合队列的密／疏和方法比较仍在每件物体上配对，另报告 17 件新材料及历史七件的分层结果。原求解器对比的 12 个 Track A 固定材料及压力对象使用自己的峰值合同，其中高于 6 的五件主材料不进入此成像队列。
- 新几何复用 Track A 主流的未用索引，峰值按 3.15 + 2.70 × ((j × 5) mod 17) / 16 分配，j 为上表先 6λ 后 8λ 的新增索引顺序，从 0 计数。不同材料分别独立抽取参数，四个形状族来自同一合成生成器。
- 开发各一件，part2_dev_6l 复用 Track A 开发 0000 的 2、6λ，part2_dev_8l 复用 Track A 开发 0001 的 8λ。它们在其他频带用相同材料和细网补采。Track A 旧 1λ 属于另几件 10λ 开发对象，无法同这两件的末频组成同物体路径。开发两件不计入确认组。

## 波型、采样与资格

二维 scalar-TM 的原无损方程为 \(J-\chi G_kJ=\chi B_k\)。细网为 \(256^2\)，方域边长 \(L=1\)，留空边界并使用原非周期 Toeplitz 传播及等面积圆盘自项。发射为满环方向的平面波，接收为半径 \(1.8L\) 有限位置的复散射场。以已知包围盘 \(a=L/2\) 统一计算 \(2ka=2\pi f\)，其中 \(f\) 为方域电尺寸。粗网真值按细粗像素的精确面积交叠计算。

| 电尺寸 | 训练发射 × 接收 | \(2ka\) | 每频带独立留出发射 |
|---:|---:|---:|---:|
| 1λ | 12 × 16 | 6.28 | 16 |
| 2λ | 16 × 24 | 12.57 | 16 |
| 3λ | 24 × 32 | 18.85 | 16 |
| 4λ | 32 × 48 | 25.13 | 16 |
| 6λ | 48 × 64 | 37.70 | 16 |
| 8λ | 64 × 72 | 50.27 | 16 |

相同频带的训练与留出用同一批接收端口。留出发射方向避开该件在所有频带内训练发射、接收方位和接收反向方位。新观测使用冻结种子的圆复高斯方向，训练复矩阵的相对 Frobenius 噪声固定为 6%、7.5% 或 9%，留出噪声独立抽样并沿用同一绝对尺度。原样复用时保留 Track A 当时加入的复噪声，按取出的训练子矩阵复核实际比例在 5%–10%。Track A 主集的 2λ、6λ 与 8λ 读数按精确角度索引取子数组并复用原始逐源审计。

新正演采用复双精度的 Track A 九点预条件与精确非零支撑消元。写入观测前，训练及留出的全部右端在原无损全域算子上逐源验证 \(\|J-\chi G_kJ-\chi B_k\|_2/\|\chi B_k\|_2 \le 10^{-8}\)。离线保留带噪与清场、每源真实残差和真材料。留出主指标用末频重建材料的原全波预测，与同一份 16 发清场和带噪场分别比较。其他频带留出用于封存后诊断。

## 文件与复现

- 在线目录 dataset_multiband/online/ 的每件 NPZ 含各频带训练测量、掩码和角度索引。multiband_data.load_online(root, case_id, side, frequencies=...) 只构造指定路径的观测和相应粗网 B、S。数值求解目录只转入 online/。按需读单频用 load_band(root, case_id, side, frequency)。
- dataset_multiband/offline/ 的真值和 16 发留出只由封存后评分程序载入。用 load_offline(root, case_id, side).high 取末频。forward/ 记录原正演资格、原始资产的相对路径及本轮费用，随离线材料保管。
- 单机分对象续跑时，已合格的频带从 .acquisition/ 下对应的对象目录恢复，完成后写入对应在线、离线和账本。原始 Track A 数据只读。PART2_TRACK_A_ROOT 可指定异地的 Track A 源码与数据位置。

以下命令从 Inv_SLAM 项目根执行。

    data_script=.artifacts/va_cie_tap_20261201/part2_large_scale_engine/multiband_data.py
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      Gaussian/.venv_nn/bin/python "$data_script" generate --cohort all --workers 5
    Gaussian/.venv_nn/bin/python "$data_script" audit --cohort all

GPU 采集使用 --workers 1 --device cuda --backend cudss，用 --case 指定单件或重复参数选多件。逐带审计见 dataset_multiband/ACQUISITION_AUDIT.json。

Mac 的完整采集与逐带审计均成功退出。正式 24 件含 132 个频带、6048 个训练与留出源，另有开发两件的 11 个频带、504 个源。正式观测精确复用 17 个频带。实际训练噪声为 5.9216%–9.7571%，正式细网峰值为 3.15–5.84998，所有原无损逐源残差最大 (9.87042	imes10^{-9})。正式补采各带累计耗时 3990.97 秒墙钟、3495.37 秒 CPU，墙钟按并行频带分别计时。正式及开发保留的新增频带合计 4263.06 秒墙钟、3739.58 秒 CPU。

6λ 开发件最初用 Mac 重栅格，和 Track A 的 XINAN 封存材料相差至多 (2.66	imes10^{-15})。正式补采直接读取旧 256² 材料原数组，避免不同机器栅格的差异。首次 1λ 前向留在 dispatch/part2_dev_6l_1l_before_frozen_material_fix.npz，另实付 20.51 秒墙钟、17.33 秒 CPU。该份复场未进入观测。

## 封存后评分

在预测树提交每条路线的 JSON 和 NPZ 后，使用 score_part2.py。评分输出单独放置。末频始终做独立 16 发原无损正演，默认三进程。实测公式、运行费用、逐发原方程残差、失败原因和复场保存在对应路线的评分 JSON 和 NPZ。metrics.csv 为末频，frequency_metrics.csv 为逐频。只有 --stage-holdout 同时计算中间频的 16 发复场，默认的逐频材料对照已按该阶段网格面积映射 256² 真材。

    work=.artifacts/va_cie_tap_20261201/part2_large_scale_engine
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      Gaussian/.venv_nn/bin/python "$work/score_part2.py" \
      --data "$work/dataset_multiband" --predictions "$work/results/sealed" \
      --out "$work/results/scored" --cohort main --workers 3

材料门沿用 Track A 定义。全图与目标内部相对 L2 均至多 0.50，半峰值 IoU 至少 0.70。背景 L2 用全图真值范数归一。另存只用全图 L2 与 IoU 的历史口径。选到空气时，独立复场有闭式零解，材料指标仍判失败。末频数据资格和材料恢复分别记录。
