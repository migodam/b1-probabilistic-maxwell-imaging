# 路线 B 的观测来源、参考材料与端口隔离

路线 B 检验在原无损圆盘元 VIE、相同实材料盒和接收合同下，冻结 PDE 响应能否让定秩电流空间更贴近物理解。层 1 和 2 使用既有观测与已曝光材料做机制诊断。层 3 和 4 的队列沿用已保存的带噪复场、入射场、原 Green 核和物理端口编号。数据准备未追加采集或生成观测。 [原请求](ORIGINAL_REQUEST.txt) · [逐案来源核验](data/SOURCE_VERIFICATION.json)

|队列|独立几何或实物组|观测 ID|逆网格视图|可复算清单|
|---|---:|---:|---:|---|
|Austria|1|6|6|[Austria](data/TRAINING_AUSTRIA.json)|
|Part 1|20|60|60|[Part 1](data/TRAINING_PART1.json)|
|历史|96|120|120|[R13、R14、SRAP](data/TRAINING_HISTORICAL.json)|
|Fresnel|5|22|22|[暗室实测](data/TRAINING_FRESNEL.json)|
|Part 2|24|24|36|[多频与共享暖启](data/TRAINING_PART2.json)|

### Austria 与单频跨网格

Austria 六条在同一个公开几何模板上改材料与采集。原 TOP/TAP 的细网投影为 150²、逆网格为 32²。ROI 为 2 m，接收环半径 3.75 m，带噪复场沿用原 10% 定范数复噪声。600 MHz 和半环数据的材料是 εr=3.5，稀疏全环数据的材料是 εr=4。名义 εr 只用于定位原始存档和离线解释。 [原数据合同](../pcie_fft_tsom_20261202/DATA_SOURCES_ZH.md)

|ID|εr|MHz|训练发 × 收|
|---|---:|---:|---:|
|austria_eps3p5_400MHz_limited180|3.5|400|10 × 20|
|austria_eps4_400MHz|4|400|20 × 40|
|austria_eps4_400MHz_sparse8tx|4|400|8 × 24|
|austria_eps5p5_400MHz|5.5|400|20 × 40|
|austria_eps7_400MHz|7|400|20 × 40|
|austria_eps3p5_600MHz|3.5|600|20 × 40|

Part 1 每件材料共有全环 10%、全环 20% 和半环 10% 三个配对观测。四组 ROI 边长为 2.0／2.7／3.5／4.0λ，分别有五件独立材料。细网 128²／160² 复场已保存。逆网为 32²／48²，每个材料还保存独立的 8 发 × 16 收复场。 [原实验手册](../../research/experiment_handbook/DATASETS_ZH.md) · [观测编号和参数](data/TRAINING_PART1.json)

历史队列为 R13 Fresh48 的 48 件、R14 Indep24 的 24 件及 SRAP Main24 的 24 件。SRAP 全环、半环各留 24 条，按同材料配对。R13／R14 共 56 条原同网格观测，沿用 Route A 的 16² 逆网格，评分用原 24² 材料格。余下 16 条保持原 36² 前向与 24² 反演。队列全部已在父实验评分。 [原数据审计](../pcie_fft_tsom_20261202/data/OFFLINE_AUDIT.json) · [历史视图](data/TRAINING_HISTORICAL.json)

### Fresnel 暗室的逐源接收与互易端口

Fresnel 2001 是两个实物配置的四条配平视图，2 GHz、24²、ROI 0.16 m，发射与接收半径为 0.72 m 和 0.76 m。Fresnel 2005 是三种实物配置的六条原阵列和十二条配平视图，6／8 GHz、60²、ROI 0.20 m，收发位于同一 1.67 m 环。入射场由原无物体数据标定。矩阵行是接收位置，列是照明，逐源只取布尔掩码允许的复端口。原始七列测量的共轭差场逐值等于训练与离线留出。全部 22 条训练视图中，接收掩码随源变化。 [数据复核](data/SOURCE_VERIFICATION.json) · [原测量合同](../pcie_fft_tsom_20261202/DATA_SOURCES_ZH.md)

2001 用有向物理端口对检查互斥。2005 根据角度统一收发网格后，将正反向映射到同一无序物理端口对。2005 的源留出使用训练中未见的发射位，接收留出使用训练发射位上的未见接收。六条原阵列只有源留出，并沿用 Route A 的互易去重版。22 条视图全部通过训练与留出互斥、源和接收留出互斥、留出内部去重检查。2005 Twin 6 GHz 交错视图用于掩码诊断，665 条训练、1,199 条源留出、286 条接收留出均为实测。 [互易零重叠逐例回执](data/SOURCE_VERIFICATION.json)

### Part 2 的多频观测与暖启

12 件 6λ 目标各用 96²／128² 两个逆网格，12 件 8λ 目标各用 128²。两种逆网格在同一目标上复用原 256² 采集。132 个正式频带均用已封存的训练复场；密序分别为 1、2、4、6λ 和 1、2、4、6、8λ，稀序分别为 1、3、6λ 和 1、3、8λ。24 份共享 1λ 暖启由原 RTX 4060／cuDSS 实付运行产生，材料网格 24²，原训练复场 12 发 × 16 收。每份原无损审计结果和候选身份都经过独立核对，暖启训练残差由原预测和存档复场复算。原前缀实际为 3.121–9.773 秒。正式上升频率以共享材料重建对应频带状态。 [原共同暖启](data/TRAINING_PART2.json) · [父实验复算](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)

### 机制诊断用的实际材料

|观测或条件|逆网／原细网|离线材料与付费来源|
|---|---:|---|
|Austria εr=4、7 与 180° 半环|32²／150²|原归档粗格材料，Route A 固定日程 FFT Soft 第一次合格非零审计（第 50 步）|
|va1_hold_005__full10，2.7λ 嵌套环|32²／128²|封存两网材料，Route A 第 50 步原物理审计|
|va1_hold_011__full10，3.5λ 开口腔|48²／160²|封存两网材料，Route A 第 50 步原物理审计|
|va1_hold_016__full10，4.0λ 开口腔|48²／160²|封存两网材料，Route A 第 50 步原物理审计|
|va1_hold_018__full10，4.0λ 异质团簇|48²／160²|封存两网材料，Route A 第 50 步原物理审计|
|part2_main_0012__6l，6λ 多环|48² 诊断／256²|同份 6λ、48 发 × 64 收的原观测。原 96² 密序 Soft CIE 的第一个合格 6λ 更新在阶段第 20 步。另有原 24² 的 1λ 和原 48² 的 2λ 暖启|
|Fresnel Twin 6 GHz 交错|60²|原实测掩码与复场，Route A 第 50 步原物理审计|

6λ 机制诊断用原盘元公式在同物理 ROI 的 48² 网格构造端口和 Green。材料用像素面积交叠重采样，细网真值和 16 个未见源保留原件。所选 1λ 暖启为 4.7394 秒，2λ 所选材料的原训练相对残差为 0.0730502，累计实付 22.7381 秒。原 6λ 早期付费点在累计 45.8777 秒。已付 Route A／Part 2 中间候选保存材料、原预测与资格记录，辅助电流没有随这些候选保存。1λ 暖启额外保存当频原物理电流。机制诊断如需纯增量锚，使用同观测导出的 DPCS 电流并另记录来源。 [逐案材料与回执路径](data/SOURCE_VERIFICATION.json)

### 加载入口与作业边界

在线调度使用 `training_roster(queue)` 与 `load_production_training(queue, case_id, side=..., frequency=...)`。入口按清单核对档案、物理发收编号及逐源通道数，正式 Part 2 拒绝 48² 诊断网格。`load_shared_prefix` 只取共同 1λ 原训练候选。层 1／2 的 `load_diagnostic` 在 Mac 单独读取显微镜材料。独立评分入口 `load_score_references` 在预测封存后读取材料和留出。生产计时不应包含诊断或评分。全部 244 个生产网格视图的实际加载监控没有打开评分档或导入评分模块。 [数据入口](routeb_data.py) · [文件监控结果](data/SOURCE_VERIFICATION.json)

从 Inv_SLAM 根使用原 NumPy／SciPy 环境可重建五份训练清单。

```bash
Gaussian/.venv_nn/bin/python -B .artifacts/pde_response_tsom_20261202/routeb_data.py --freeze-training
```

清单只冻结观测与初始化来源。逐源 PR、材料和电流权重、先验、有效秩、停机定义及实际费用由层 3／4 各自的共同合同冻结。E01／E02 的开方门为 10⁻³，对应平方量 10⁻⁶。NIE 首段门为开方量 10⁻²。E03／E04 要求保留本征坐标和逐源度量的区别。E05 区分可行盒和 prior。E06 的实际付费前缀包括观测加载、首次设置和已完成原物理审计。 [E01–E06 原始勘误](../../research/experiment_handbook/BASELINES_AND_ERRATA_ZH.md)
