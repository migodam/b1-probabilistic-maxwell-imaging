# 路线 B 封存与独立评分

在线轨迹按观测 ID 和方法保存候选材料、已付原无损复场和逐源残差。候选的选择量为原接收损失加共同材料先验。独立评分先查冻结合同、候选身份和完成时刻，再另开材料标签与留出复场。未开跑、完整失败、超出截止及物理复核失败均保留状态。 [数据合同](DATA_SOURCES_ZH.md) · [评分入口](routeb_score.py)

### 三个评分前缀

|前缀|选择规则|
|---|---|
|各法全额|该方法在预算内已完成且通过原无损审计的全部候选|
|共同实付墙钟|同观测同设备的比较中取各臂有效实付墙钟的最小值。候选用观测加载时间加原审计完成时间判断|
|共同已付更新步数|取各臂实际更新总数的最小值。候选须已付原审计并在该步数内。表中记录是否恰在截止步有可用审计|

三个前缀都按最小已封存原目标选点，原目标相等时取先完成的候选。正式同设备比较不能用先前路线的异机结果补缺。耗时与步数是两个独立前缀，任何候选均须先通过物理解资格。 [E06 原基线勘误](../../research/experiment_handbook/BASELINES_AND_ERRATA_ZH.md)

### 原无损物理与式 (13.5)

小网格用双精度原盘元矩阵和精确非零支撑直接分解。大网格用原盘元 FFT 作用和原 Part 2 已集成九点预条件求解，最终在全格重新计算原状态残差。再用真实掩码计算训练、留出源和留出接收复场误差，原训练预测与原目标回执同时独立核对。逐源状态门为 5×10⁻⁸，训练复场复算门为 5×10⁻⁷。在线候选与离线评分各自记录实际费用。 [父实验原无损引擎](../va_cie_tap_20261201/part2_large_scale_engine/volume_engine.py)

若全额所选候选保存了对应辅助电流 $\widehat J$，独立构造未加权缺陷 $R=A_m\widehat J-mB$，把 $R$ 作为另一个右端求 $A_m^{-1}R$。在每个合法端口核对复向量闭合

$$
F(m)-Y=(S\widehat J-Y)-SA_m^{-1}R.
$$

同一已见源的接收留出也能核对式 (13.5)。未见源直接预测原物理复场。没有归档辅助电流的候选保留其原物理评分及缺失状态。 [理论推导](THEORY_REFINEMENT_B_ZH.md)

### 材料和统计

材料全图与内部误差按相应真值范数归一，背景误差按全图真值范数归一。一般合成材料以真值峰值 10% 定内部、50% 定 IoU 支撑。R13／R14 用原 24² 评分格，阈值沿用原材料规范。实测按原空场校准与互易去重后只给端口成绩。统计先在同一独立材料或实物中聚合噪声、孔径、频带、逆网格和日程的配对差值，再对材料或实物做 10,000 次配对 Bootstrap。Austria 六个条件共一个几何组，保留配对差值和实际覆盖率。 [原评分口径](../pcie_fft_tsom_20261202/pcie_score.py) · [冻结观测](DATA_SOURCES_ZH.md)

### 复现命令

`seal` 保存队列、方法、比较组、合同和输入文件的存档状态。`score` 使用同一个封存回执。单频轨迹目录为 `RUN/OBSERVATION/ARM`，Part 2 目录为 `RUN/OBSERVATION/{SIDE}sq/SCHEDULE/ARM`。两个目录分别以 `.json` 与 `.npz` 保存回执和数组。对于因物理闸门缩减的清晰范围，在封存前给定准确的 `--ids` 或 `--plan`。显式 `--allow-missing` 允许按计划保存有缺格的实际情况。

```bash
python -B routeb_score.py seal --run RUN --seal SCORE/PREDICTION_SEAL.json \
  --contract FROZEN_CONTRACT.json --queue austria part1 \
  --ids OBSERVATION_ID --arms fourier_hard pde_hard fourier_soft pde_soft
python -B routeb_score.py score --run RUN --seal SCORE/PREDICTION_SEAL.json --out SCORE
```

输出包含逐前缀指标、支付回执、候选演化、按观测与按物体的配对、区间，以及实际重解的复场和状态残差。 [评分器复核](verification/scorer_parent_replay/summary.json)

RTX 多频回执从已经返回的完整作业目录读取。每个指定网格的两条日程、七种方法构成 14 条完整轨迹，评分前同时核对原作业回执、所有预测文件和逐频共同暖启身份。共墙钟的多频时钟已经算入共同 1λ 暖启和各频带端口设置。共更新步数按末频交替更新记账，原共同物理微调仍参加全额及共墙钟。DBIM 等没有同单位末频交替更新的路线保留共墙钟比较。保存的物理电流单独核对原状态和训练复场。真实辅助电流随所选候选留存时才核对式 (13.5)。Part 2 的 16 个新源同时保留原无噪与原带噪预测误差。 [冻结的可执行队列](dispatch/plan.freeze.json)

```bash
python -B routeb_score.py seal --run dispatch/returned/routeb_narrowed_v1 \
  --seal SCORE/PREDICTION_SEAL.json --contract dispatch/plan.freeze.json \
  --plan dispatch/plan.freeze.json --arms fourier_hard pde_hard fourier_soft pde_soft \
  fourier_unanchored_hard classic_hard dbim
python -B routeb_score.py score --run dispatch/returned/routeb_narrowed_v1 \
  --seal SCORE/PREDICTION_SEAL.json --out SCORE
```
