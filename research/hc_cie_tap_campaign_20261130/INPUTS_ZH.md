# TAP 数据合同

检验在同一标量 TM 观测和同一个原物理验收标准下，逐源的物理反馈能否改善材料重建及未见端口预测。沿用已经保存的有噪复场。对补齐孔径配对的对象，在求解前固定该对象的源、网格、原通道噪声、接收扩展及记账口径。

## 84 个 Stage 1 观测

| 数据族 | 完整 ID 与原观测 | 独立材料或实物口径 |
| --- | --- | --- |
| TOP Austria 六条件 | `austria_eps3p5_400MHz_limited180`、`austria_eps4_400MHz`、`austria_eps4_400MHz_sparse8tx`、`austria_eps5p5_400MHz`、`austria_eps7_400MHz`、`austria_eps3p5_600MHz`。150²→32²，定范数 10% 的原复噪声。四个全环各 20×40，一个半环 10×20，稀疏 8×24 | 同一模板的四个介电对比条件，频率和阵列按对子保留 |
| R13 fresh48 | `r13_fresh_0000`–`r13_fresh_0047`。32 全环、16 半环。36²→24² 共 12 件，其余同网格 | 48 件独立、已公开评分 |
| R14 independent24 | `r14_new_0000`–`r14_new_0023`。16 全环、8 半环。36²→24² 共 4 件，其余同网格 | 24 件独立、已公开评分 |
| TOP Fresnel 2005 | `FoamTwinDielTM_8GHz_13tx`、`FoamTwinDielTM_8GHz_6tx`、`FoamDielIntTM_6GHz_6tx`、`FoamDielIntTM_8GHz_6tx`、`FoamDielExtTM_6GHz_6tx`、`FoamDielExtTM_8GHz_6tx`。60²，0.20 m 反演区，发收半径 1.67 m | Institut Fresnel 的 Twin、Int、Ext 三个公开实物设置 |

R13/R14 全环的两个源条件各有 24 件（6 或 12 个发射，每源 48 接收）；半环的 24 件均为 12 发射，每源 24 接收。原始圆对称复高斯噪声标称 RMS 为 1% 或 2%。每个观测继承其实际圆盘半径、波数、中心、噪声标准差和噪声球。材料盒 TOP 与 Fresnel 为 [0,20]，R13/R14 为 [0.02,20]。归档 `case.m_init` 与上一轮统一起点 `case.historical_start` 分别暴露。R13/R14 前者为 0.1，后者为 0.02。平滑和 TV 均继承 10⁻⁴，TV 平滑尺度 0.01，边差分尺度 1/19.5。

Fresnel 2005 每个已测发射有 241 个真实接收，数组保留 360 行原接收坐标。Twin 的两个条件分别为训练/源留出 3133/1205 和 1446/2892 个复数通道。Int/Ext 四条件各 1446/482。原始掩膜将全体合法接收用于选定训练源，独立接收留出由下述冻结平衡布局提供。散射场为原始 `.exp` 总场减空场后取共轭，源校准复用 TOP。数据追溯见 [TOP 生成代码](../../research/top_venue_killtest_20261120/run_killtest.py) 和 [手册观测登记](../../research/experiment_handbook/OBSERVATIONS.csv)。

## 上一轮实际执行与 96 个材料

[上一轮 CSV](reference/vl_benchmark_20261129.csv) 有 1204 行，172 个不同观测，每观测七臂。84 个 Stage 1 观测之外，SRAP Main24 各有 24 个 `pw360_10x20` 和 `pw180_10x20`，六个有代表性的同批对象各另有 `pw120_10x20`、`ls_arc_10x20`、`ls_line_opposite_10x20` 和 `ls_line_same_10x20`。余下 16 个观测为四个对象乘 5%、10%、20%、30% 四种噪声级。把重复阵列、频率和噪声计作配对条件。

96 个材料为 R13 48、R14 24、SRAP 24。原归档共有 72 个全环观测和 48 个半环观测，其中只有 SRAP 的 24 件已具备同材料的全/半原样配对。R13/R14 原始全环与半环对象集合互斥，所以仅用原归档合并比较无法区分孔径变化与材料变化。

补齐的配对采用 `__paired_full` 与 `__paired_half`。现存视图按原数组复用。对原有全环的 48 件，半环严格取其前 24 个接收行。对原有半环的 24 件，离线以封存正演材料和原网格、源、圆盘核求解一次正演，其中 23 件用 24²、一件用 36²。原半环的所有复场值按位保留。新增行来自同一批正演电流，新增接收噪声按每物体固定种子产生，用原归档标准差。裁剪或扩展视图按真实通道数重算 CN99 噪声球。变体明确区别原样观测、原样切片和带新增正演通道的派生观测。生成回执记录原半环干净场回放误差、状态残差、LU、右端列数和费用。该配对保持发射列数，支持针对接收孔径的材料内比较。

`PAIRED_APERTURE_IDS` 已有 192 个可读取的观测。复核中 R13/R14 的配对共享 24 行复场逐元素一致，SRAP 的同对象两视图材料数组逐元素一致。24 次扩展正演共计 288 个复右端、1.21 CPU 秒，原半环的无噪复场回放相对误差最大 1.89×10⁻¹⁴。每个扩展档的 `generation_json` 保存逐件费用。

上一轮 Austria 噪声配方有可重放种子，12 份派生复场与上一轮程序重放逐元素一致。R13 0044 的上一轮噪声使用了进程相关的 Python `hash()`，历史端点只存材料，因此旧 4 个噪声变体标作种子未封存。新 R13 0044 变体带 `__tap_noise05_v1` 等后缀，采用 20261130 固定种子。同一对象各噪声级共享一个复扰动方向。离线准备的派生档只存带噪观测及生成参数。

## Fresnel 平衡布局与独立端口

[Track 4 冻结合同](reference/fresnel_balanced/FREEZE.md) 保存两个真实布局的物理通道掩膜、原频率复场和统一留出。连续、交错均使用相同的合法训练边数。2005 共 12 个布局条件，2001 共 4 个布局条件。源留出采用两种布局都未训练的发射列。接收留出来自两种布局共享的发射列，在预留接收弧中两法均无训练值。2005 的同址收发按无向物理边去重。2001 的收发半径不同（0.72/0.76 m），保留实测方向。

| 归档实物与频率 | 每布局训练源 | 每布局训练复通道 | 共同源留出 | 共同接收留出 |
| --- | ---: | ---: | ---: | ---: |
| 2001 dielTM_dec8f 2 GHz | 18 | 299 | 441 | 108 |
| 2001 twodielTM_8f 2 GHz | 18 | 299 | 441 | 108 |
| 2005 Twin 6 或 8 GHz | 9 | 665 | 1199 | 286 |
| 2005 Int 或 Ext 6 或 8 GHz | 4 | 304 | 481 | 116 |

2001 的完整采集为 36 发射、72 接收网格，每源 49 个真实通道。上一轮[报告中的 8/8](reference/fresnel_balanced/REPORT_ZH.md) 指有改善的八个实物频次条件。采用上述 18 源存档。两件 2001 实物沿用 24²、0.16 m、2 GHz 的原模型。实测发布指标采用留出复场，材料图没有逐像素真值。

## 输入封装及复现

[Stage 1 清单](stage1_online/manifest.json) 有 84 个观测和 8 个共享算子，压缩数组共 48,985,127 字节。每个观测文件的字段为 `B,Y,mask,source_ids,receiver_ids,m_init`。共享算子文件的字段为 `S,centers,kernel0,shape,k0,radius`。数组保留原精度，源和接收 ID 按原采集零基编号。未测位置的 Y 显式为零，残差与其伴随同时通过同一布尔掩膜。BLAKE2b 用于封装去重和回传核验，归档逐数组对照另走数值核验。

`load_case(obs_key, bundle=path)` 只读取便携封装，部署需 Python、NumPy、SciPy、[campaign_inputs.py](campaign_inputs.py) 和 `stage1_online/`。便携核含原波数的非周期 Toeplitz 嵌入，`case.green(alpha)` 可在 CPU 构造符合原核约定的衰减算子。离线用 `load_truth(obs_key)`、`load_heldout(obs_key, split)`。历史 TOP 用 `split="source"`，Track 4 可分别使用 `"source"`、`"receiver"` 和明确的 `"source_all"`、`"receiver_all"`。

补充便携包合并原 172 个观测（R13 0044 的四个噪声条件使用本轮命名重放）、96 件的全/半接收配对及 16 个冻结实测布局。SRAP 的 48 个配对视图已经计入原 172。合并后有 332 个可读 ID、260 个观测文件、17 个共享算子，NPZ 文件合计 105,936,054 字节。72 个 R13/R14 原样配对别名通过清单中的 `stored_as` 指向同一个观测文件。包内字段沿用 Stage 1，两包均可由同一读取器打开。部署补充包时携带当前 `campaign_inputs.py` 和 `supplement_online/`。 [补充清单](supplement_online/manifest.json)

从项目根目录运行以下命令。重新封装到新目录用 `export-stage1 --bundle <path>`。

```sh
Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/campaign_inputs.py verify-stage1 --compare-archives
Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/campaign_inputs.py verify-supplement --compare-archives
Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/campaign_inputs.py inventory
Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/campaign_inputs.py prepare-noise
Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/campaign_inputs.py prepare-pair-extensions
```

## 离线来源与形状审计

已检查 1,536 个规划训练材料、192 个规划验证材料、8 个独立压力材料、4 个开发材料、历史 96 个材料及 Austria 一个几何模板。合成规划使用本轮独立种子。只生成支撑掩膜用于检查，没有生成训练或验证复场，也没有读取预测。以固定方向和位置在 24²/32² 上比较 BLAKE2b 支撑指纹，两种网格的跨组完全相同掩膜均为零。R13/R14 在原网格取实材料大于 0.6，SRAP 和 Austria 取大于原材料峰值 10%，随后按中心邻近采样到两种尺寸。压力材料另保存其 64²/128² 原网格指纹。

零完全相等指纹的结论限于上述阈值和离散表示。同一固定方向与位置的最大模糊 IoU，训练对验证为 0.9753，训练对压力为 0.9286，训练对历史 96 件为 0.6478。规划训练、验证及压力材料共享生成形状族。精确检查和模糊重叠的数值均可复查。 [来源及掩膜审计](LEAKAGE_AUDIT.json)

实测由原件的源 ID、接收 ID、频率三列验证方向通道及物理缺测。16 个冻结平衡布局的训练与源、接收留出均无有向或互易边交集。TOP 的六个阶段 1 条件按原始源留出处理，有向交集为零。若按共址无向边计，Twin 13/6 发射分别有 47/48 条对应反向边，Int、Ext 四个条件各 8 条，所以物理独立的留出结论应从冻结平衡控制读取。Fresnel 无对应的逐像素材料真值，几何指纹结论仅涉及合成材料。

运行 `Gaussian/.venv_nn/bin/python -B .artifacts/hc_cie_tap_campaign_20261130/leakage_audit.py` 可复核来源、支撑和端口分隔。精确预检 PASS 记录的是规划身份。训练资格仍由独立物理闸门决定，完成实际训练数据准备后还须核对封存对象清单。

已完成实际复核。1,536 件训练材料与 192 件独立选权重材料的最终清单均与预登记支撑和种子一致，跨组的来源及离散支撑指纹交集为零。五件 Fresnel 实物使用冻结权重直接推理。原始六观测各有单独去互易边评分，配平组按原物理缺失掩码直接使用共同独立留出。[实际清单审计](LEAKAGE_AUDIT.json) · [最终训练身份](weights/WEIGHTS_FROZEN.json)
