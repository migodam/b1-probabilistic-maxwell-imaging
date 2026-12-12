# P3-v2 复算与交接

[研究报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [三维图册](atlas.html) · [校准](calibration/CALIBRATION_ZH.md) · [复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p3-v2-siegel-20261212) · [观测清单](evidence/observations.csv)

## 从这里恢复

研究由 V8、原高分辨率三维对照及 P3 第一轮引出。原文位置为 [V8](../port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md)、[P3 结果](../pm_ext_p3_manifold_riemannian_20261212/REPORT_ZH.md)、[P3 理论](../pm_ext_p3_manifold_riemannian_20261212/THEORY_ZH.md)。本轮 Astra 负责理论、设计、近边界、定向、三维盲测及总复核，Sol 负责编制和复算 64 口部分。独立材料数和标签状态见[研究起点](CLAIMS_ZH.md)与各预案。

用户要检验的是，能否把历史案例的定号、近无源边界的几何求解和含噪校准，扩展成在高对比多体模上具有可靠证书的通用方法。最重要的留存结果为 8 件新闭腔材料、15 个 64 口前端、6 件已曝光的跨频迁移、12 个独立合成模网络及两套实测补充。所有首要实验均有保存端点。**没有实体 12 口换接验证，也没有仅靠固定对角加载的普适无歧义证明。** 具体反例与同机费用在[主报告](REPORT_ZH.md)。

## 最短复查

Release 标签 `pm-p3-v2-siegel-20261212`，资产 `pm-p3-v2-siegel-20261212-replay.zip`。下载该附件并解到一个新目录，保留相对目录和隐藏的 `.artifacts`。GitHub 自动生成的源码压缩包不含原始数组。脚本从自身位置查找依赖。以下从解压根运行。复算请用新副本，评分和绘图会写同名输出。

```bash
v=research/pm_ext_p3_v2_siegel_symplectic_flagship_20261212
python3.13 -m venv .venv
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -r "$v/requirements.txt"
bash "$v/reproduce.sh" audit
```

`audit` 用独立编码验证已存波、材料和候选代表，重新核验 64 口整数证据，并测试块图符号、圆盘基、加载导数和信赖域 KKT。预期八件、31 个浮点物理秩二反例，64 口 3458 份对偶、2400 份可行下界、1202 个物理端点记录。31 是两种码数与多方法交叉的诊断数。各报表见 [audit.csv](evidence/audit.csv)、[rank2.csv](evidence/rank2.csv) 和 [replay.csv](calibration/replay.csv)。

```bash
bash "$v/reproduce.sh" score
bash "$v/reproduce.sh" figures
bash "$v/reproduce.sh" fresh
```

- `score` 从包中保存的端点重算原三轮近边界表、旧 72 个方向界、三维材料及符号、迁移和等时分析。64 口表格另见[专用命令](calibration/REPRODUCE_ZH.md)。脚本不必连接网络。
- `figures` 生成矢量 PDF / SVG、交互切片和中文 HTML，输出到本目录和 `figures/`。网页数学排版通过 MathJax，原文和 SVG/PDF 可离线使用。
- `fresh` 读取原历史观测，使用本轮保存的新件种子重生成全部新件，随后重求几何、三维和射频结果。默认输出在 `.artifacts/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/fresh`。可将 `P3V2_OUT` 设为全新的绝对路径，`P3V2_TABLES` 默认在该路径的 `tables/`。64 口另走 `V2_RF_STORE`，校准表仍写在代码副本。中断续算复用同名端点，切换求解代码时请换新输出位置。原 P3 和 V8 拟合以已发表端点作为共同输入，本包不重新求解其所有历史研究。第一轮出现的未稳定 Cholesky 失败保留在 `edge/first13`，现行重跑已加 QR 回退。
- 测试机为 Apple M4、24 GB，Python 3.13.13，CPU 复双精度。两档三维求解由 `blind_run.sh` 分两个进程，BLAS 各一线程。没有 GPU 加速主张。若用项目原环境，可直接指定 `PYTHON="$PWD/Gaussian/.venv_nn/bin/python"`，作图另需本轮依赖。对浮点近并列、不同 LAPACK 的符号顺序及迭代停止，请保留新端点，与原始观测和分数配对核查。

## 分支与封存顺序

| 入口与数据 | 线上可读 | 离线与证据 |
|---|---|---|
| [近边界](edge/FREEZE_ZH.md) · [两项修正](edge/REVISION_ZH.md) · [测地线](edge/GEODESIC_ZH.md) | `edge/legal`，每条先验网络、码、训练波和尺度 | `edge/vault`、`edge/pred`、`revpred`、`geodesic.npz`、`npl.npz`。图 1 与图 2 |
| [老材料留一](CERT_FREEZE_ZH.md) · [追加](CERT_REVISED_ZH.md) | 原 P3 `network/choice/pilot/pilot_siegel`、高分辨率研究 `stage1/legal`。外折只读训练五件标签 | [阈值](evidence/cert_online.csv)及[失覆盖](evidence/cert.csv)，每材料内 12 条取最坏，不按频点当独立样本 |
| [盲测合同](BLIND_FREEZE_ZH.md) · [算法](SOLVER_FREEZE_ZH.md) | `blind/legal` 的训练频率、标称空室、PIN 表、带噪波。stale 只给重标试验。先完成 D24，再读 `cross` | `diag_seal.json`、`blind_seal.json` 为批次完成清单；生成器与离线评分才读 `vault`。顺序隔离，非防篡改托管 |
| [迁移](TRANSFER_ZH.md) · [等时](EQUAL_TIME_ZH.md) | 九码拟合只使用前九组，`nine_seal.json` 后才读取换接波。旧 16 口的 s_fit 仅取 fast 档 | `combo_seal.json`、`transfer/noise.npz`，所有标签已曝光，不能另计盲测 |
| [64 口](calibration/FREEZE_ZH.md) | `calibration/legal` 60 个母数组，十个配对视图 | `truth`、`predictions`、`refined`，实际 365 件文件；[独立核验](calibration/audit_rf.py) |

每个新件 `B01` 至 `B08`，文件后缀 `_65.npz` 或 `_80.npz`。频率索引 0–3。每件 H1 为全部训练频点的新接收，H2 在文件中索引 4 的新频率。`blind/pred/net_*` 保存原代表和指标，`graph_*` 保存跨层边、33 节点图、对偶余项与重标判断。`orig` 是逐码留一原被动 Cayley，`cayley` 是单岭基准，`chord` 是弦回缩，`project` 是相同边界的欧氏控制。`direct` 为一步原波，`secant` 为精确双边重算，`exchange` 为 9+15 的一步法。`combo_*` 为等时二阶段补验。`blind/pred/*/Bnn_ss.npz` 中 `x` 是材料、`trace` 按试步保存目标前后值、阻尼、预测下降及比值。公共模型设置与曝光史详见合同。

固定观测索引见 [1336 条登记](evidence/observations.csv)。索引包括派生条件。NIST 的机械状态、频点与重复均配对。热噪方向与独立真值不交给在线解算器。`figures/` 的 16 套体模向量面板按 `Bnn_ss.pdf` 或 `.svg` 命名。图 1–6 的源程序分别为 `figures.py`、`diagnostics.py`、`figures.py`、`comparisons.py`、`comparisons.py`、`calibration/figures_rf.py`。

## 外部资料与使用说明

1. Andrew Gregory，英国国家物理实验室，[NPL MAT 58](https://eprintspublications.npl.co.uk/9304/3/MAT58.pdf)，2021。[随附数据快照](https://github.com/scikit-rf/scikit-rf/tree/9c615782a0489d0fdff28cf083d0dc99b9f64217/skrf/tests/qfactor_data) 的 Notes_and_Licence.txt、Table6c27.txt 与 Figure6b.txt，CC0。保留原仪器相位，复参数背景只约束标量圆盘。这里的 `both` 是标量弦步，使用单位圆盘分量阻尼，和模网络 `both` 的强缩放不同。
2. Richard Candell、Mohamed Kashef Hany、Karl Montgomery，2026，[NIST Reverberation Chamber S-Parameter Dataset for Deep Learning-Based Position Inference](https://doi.org/10.18434/mds2-4091)，v1.0.0，National Institute of Standards and Technology。[原始重复实验](https://data.nist.gov/od/ds/ark:/88434/mds2-4091/uncertainty/repeatability.zip) 保持原包，遵守 [NIST 数据使用说明](https://www.nist.gov/open/license)。仅分析其中 5 个频率的配对读数，按 Touchstone 的 S11、S21、S12、S22 顺序取列并共轭至本文相量。结果与算法解释由本研究负责，仪器与厂商名称仅标识实验条件。
3. 原加载、网络和 12³/6³ 闭腔算子依赖从各父研究按相对路径收录。`package.py` 是在项目工作区组装附件的脚本，重放无需再次打包。第一轮 64 口旧母波与列真值一并保留，以便重建同噪声桥接干预。阵列与成像数据均为仿真。
4. 方向判据、对偶半径与严格秩二反例见[证明](THEORY_ZH.md)。真实硬件若不能独立测量交叉项，不能将换接的同时置信水平套用在 D24。真实校准漂移、另一批未曝光的高分辨率腔体和可测的分辨率仍是外推边界。
