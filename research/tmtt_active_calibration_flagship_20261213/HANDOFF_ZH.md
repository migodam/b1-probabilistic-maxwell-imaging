# 主动校准复算与交接

[中文主文](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [大阵列](arrays/ARRAYS_ZH.md) · [源码目录](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/tmtt_active_calibration_flagship_20261213) · [版本附件](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tmtt-active-calibration-20261213)

**可复算的结论。** 12 个新合成 DUT 的逐件最大密格误差均低于 0.692%，固定候选集下复杂度惩罚的闭区间上界也通过。实测级联的固定宽带模型在五组公开实物记录上均未通过，独立测量的前端和开关板仍缺。报告没有现场放行授权。

## 1　下载与运行

在空工作目录解压[主包 tmtt-rf-20261213.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/tmtt-active-calibration-20261213/tmtt-rf-20261213.zip)和[阵列包 tmtt-arrays-20261213.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/tmtt-active-calibration-20261213/tmtt-arrays-20261213.zip)。两包共用同一根目录，解压后有 `research/` 与隐藏的 `.artifacts/`。只复算小端口、历史、实测、全波和直接模态臂时只需主包，1.15 GB 的阵列包另存 1,180 个阵列条件的原波、解和消融。

使用 Python 3.13。实跑环境为 Apple M4、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、scikit-rf 2.3.0、Markdown 3.11.4。默认取工作区已有解释器或 python3。缺少数值依赖时脚本使用该解释器的 pip 写到本任务下的 deps。可预先在独立环境安装[锁定依赖](requirements.txt)，以 `TMTT_PYTHON` 指定解释器的绝对路径。主程序固定单 BLAS 线程。

```sh
p=research/tmtt_active_calibration_flagship_20261213
sh "$p/reproduce.sh"
```

此为已经从隔离的主包文件树和指定阵列存储实际跑通的默认流程。读取封存预测，重新执行评分、留数重建、密格、PR 核验、参数界、故障定位统计、接点失配、代表元检查、同符号对照、外部原波和作图。主结果保留，复算副本写入 `.artifacts/tmtt_active_calibration_flagship_20261213/replay/` 下的 tables、array_src 和 figures。日志中出现三个条件协方差分解失败是预期的历史故障复核，随后自动接口重试，两个扫频都拒绝。

```sh
# 只有主包时
sh "$p/reproduce.sh" rf

# 全流程重新生成、估计、评分和作图
TMTT_OUT="$PWD/.artifacts/tmtt-replicate-01" sh "$p/reproduce.sh" fresh
```

`fresh` 需指向新的输出目录。依次重造同种子电路、封存三批结果、运行外部和工程试验、重建阵列。旧 P4 与 P8 原波从主包读取。二次运行同一网表是重复性检查，不能重新获得未曝光盲测。各计算模块已实跑，最后统一脚本的独立验收使用默认 replay 模式，未另开第二次完整 fresh 优化。跨平台根次序、并列符号和病态端点允许有差异。若单独放置阵列档，给 `TMTT_ARRAY_STORE` 设置含 legal、truth、predictions、ablation 的目录。运行 fresh 时不要把此变量指向原档。

## 2　接口与故障状态

[engine.py](engine.py) 是公开入口。下例在解压根运行，输入只读封存的合法波。新的分布板需把按相同口序和参考面表征的板传给 `characterize`。默认板只适配原 141 点频率。输出导纳均以 50 Ω 归一，除以 50 得西门子。

```python
import sys
from pathlib import Path
root = Path.cwd()
p = root / "research/tmtt_active_calibration_flagship_20261213"
sys.path[:0] = [str(p), str(root / ".artifacts" / p.name / "deps")]
from engine import calibrate, evaluate, O, np

with np.load(O / "blind/legal/b01.npz") as z:
    result, log = calibrate(wave=z["wave"], controls=False)
if result["issue"]:
    Y_SI = evaluate(result, np.linspace(.5, 4, 14001)) / 50

with np.load(O / "kits/input/VAT6_reciprocal.npz") as z:
    j = 20
    rel = calibrate(loads=z["loads"], waves=z["bg"][:, j],
                    target=z["w"][j], heldloads=z["hold"][j])
    absolute = calibrate(loads=z["loads"], waves=z["absolute_w"][:, j],
                         series_wave=z["v"][j], r=.65)
    delta_Y_SI = rel["delta_y"] / 50
    Y_SI = absolute["y"] / 50
```

- `calibrate("additive", waves=w, g=.58)` 对应 2、3、4 态加性合同。`waves` 第一维是状态，二维方阵维度统一为端口数。该分支只适用于固定串联误差。
- `calibrate(loads=..., waves=..., target=...)` 逐频选择共享图表。小端一般法是齐次 SVD。大端一般法要求准确的五态结构。显式 `reciprocal=False` 可覆盖对称性检验。`series_wave` 与正数 `r` 选择直接串联读出。`M` 是复合图表，不能将其每个块解释为独立仪器真值。
- `wave` 为八态数组，形状为 $8\times F\times n\times n$，依次 OFF、g、2g、标号、桥、重复 A、B、C。正式小板实验为二口与四口。`calibrate("downstream", ...)` 保留冻结算法的原读出与原错误。`auto` 额外保留 `repeat_alarm`、`issue` 和失败重试。`status=ok` 表示已得数值拟合，`issue` 只检查重复和拟合诊断。已知 q 面共模、分数错频均可能绕过它。`reject` 表示剩余格数不足，`numerical_reject` 表示计算失败。复查粒度见 `jump,phase,shift,drop,absent,keep` 和 log 中每个锚与候选记录。
- `policy=Policy(penalty=...)` 改复杂度惩罚。重新读出时将同一参数传给 `evaluate`。`sensitivity` 仅改变两类 Hankel 强度下限与相位检验的卡方判线。`pre=True` 是固定最终权重下的修正前读出。
- `wave,loads,series_arms=(r,s),f_ghz` 一起给出时，走 [scalable.resolve](scalable.py)。臂必须是归一化直接标量臂，`s` 随频率变化。`basis` 可省略，给出实正交基才启用逐模正实拟合。大端口的分布板共享校准采用 [arrays.fit](arrays/REPRODUCE_ZH.md)。其支路与标量臂的附加信息不同。

## 3　数据、生成史和计数

[1,466 条观测索引](evidence/observations.csv)按数据族给出 object_id、observation_id、版本和相对路径。样品数按物理网络计，读数、噪声版本、配对前端、故障和求解方法都不独立。下文路径以 `.artifacts/tmtt_active_calibration_flagship_20261213/` 为基准，历史文件另有目录。

| 族 | 视图数 | 合法输入与离线判读 |
|---|---:|---|
| blind | 12 | `blind/legal` 的匿名 wave。全部预测落盘后才配 `blind/vault/key.json`、网表与外载 |
| history | 123 | P4-v2 120 条与 P8-v2 3 条反例。历史输入根为 `.artifacts/`。只取 C 文件和对应 ab 文件的 prefix，或 legal_raw_wave |
| array | 1,180 | `arrays/legal/index.csv` 指向 540 包。每口数 15 个既有电路。truth 仅评分可见 |
| transfer | 85 | 7 组三臂、18 组标准及方向条件、60 组短序列。实测 4 份双口、1 份单口。两种 EM 前端连接同一滤波器 |
| stress | 64 | `multi/legal` 的 38 份和 `mems/legal` 的 26 份，均源于 T01 与 T07。后者生成 50 条声明条件 |
| direct | 2 | `large/wave16.npz`、`wave64.npz` 的九态、已知臂与模态设计。真值单独保存 |

**Pillar 1 新增。** Astra 负责物理合同、反证、盲波与小端口、全波、实测、标准、压力研究和裁决。Sol 实施 16、64 口阵列、成对消融和反事实验证。主线程另直接从复矩阵重算 64 口 6 GHz 双标号三组中位值。独立留数程序复查 135 份封存预测，采样点元素最大差 $7.31\times10^{-12}$ 以内。16 和 64 口逐模留数重建的最大差 $6.67\times10^{-16}$ 以内。

**继承资料。** 母稿 `port_maxwell_v6_blueprint_20261209/port_maxwell_report_v81.tex` 第 2、3 节提供参考面、图表与分布臂。P3-v2 的辛切向、BM 和近边界历史来自 `pm_ext_p3_v2_siegel_symplectic_flagship_20261212`。P8-v2 Part A 的极点筛选、P8 首轮 VF、P4-v2 §6 的条件检测分别来自 `pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212`、`pm_ext_p8_causal_loewner_debye_20261212`、`pm_ext_p4_v2_adaptive_norm_bae_20261212`。母电路来自 hardware_bench、regime3_dispersive_closure 和 full_audit_remediation。主包保持内核原相对路径，[package.py](package.py)列出所需文件。首轮的扩阶端点、.995 模态子表及 600 条桥结果是历史资料，未重新运行原研究全部任务。

**公开测量。** [LibreVNA 测量说明与原始 Touchstone](https://github.com/jankae/LibreVNA/tree/e21e2fe218b7cc61dca85f3897a945711118389d/Documentation/Measurements) 按该版本读取，原始三文件、说明和项目 GPL v3 许可在 raw。Andrew P. Gregory 的 [NPL MAT 58](https://eprintspublications.npl.co.uk/9304/) 配套 [Table6c27 与 CC0 说明](https://github.com/scikit-rf/scikit-rf/tree/9c615782a0489d0fdff28cf083d0dc99b9f64217/skrf/tests/qfactor_data) 在 P3-v2 的 edge/raw。NIST 的 [Richard Candell、Mohamed Kashef Hany、Karl Montgomery 数据集](https://doi.org/10.18434/mds2-4091) 取一次原始 T0_S0 扫描。只附该次 s2p。所有板、寄生和线缆级联均以附带函数数值生成。第三方资产沿用各自来源的许可和引用要求。

## 4　快速证据索引

- [预注册合同](FREEZE_ZH.md)、[盲测主表](evidence/blind.csv)、[权重与候选](evidence/blind_models.csv)、[闭区间和端点](evidence/blind_penalty.csv)、[同时扰动](evidence/sensitivity.csv)、[原 f05 两端](evidence/old_f05.csv)、[独立复读](evidence/replay.csv)。
- [标准套件](evidence/classical.csv)、[自动判别](evidence/auto.csv)、[加性序列](evidence/additive_replay.csv)、[原生实测与全波](evidence/external.csv)、[逐元素极零根](evidence/roots.csv)、[修正前后](evidence/transfer_replay.csv)、[网格误差](evidence/mesh.csv)。
- [三臂故障](evidence/fault_dense.csv)、[多臂和分数格](evidence/multi.csv)、[板公差](evidence/mems.csv)、[误差协方差定位](evidence/badcov.csv)、[重试](evidence/recovered.csv)。
- [阵列逐例](arrays/results.csv)、[开路组](arrays/faults.csv)、[串扰组](arrays/crosstalk.csv)、[无噪替代解](arrays/aliases.csv)、[同符号消融](arrays/ablation_summary.csv)、[费用](arrays/time.csv)、[规模扩展](evidence/large.csv)。

外部条件的 `external/*.npz` 同时保存原始和互易代理记录、采样索引、夹具与预测。仅 wave、已知频率和板进入恢复。`physical_dense` 和 `mapped_dense` 是模型推断，`roots.csv` 的零点是相应导纳元素的零，不能视作整个二端口的传输零点。腔体图采用单独的反射模型，参数见 `external/npl_fit.json`。阵列主档的数值证明文件见[阵列复算](arrays/REPRODUCE_ZH.md)。

## 5　尚未跨过的门槛

此版本可用于比较校准序列、算法和已知板的几何设计。未经独立台架计量，不能承诺 MEMS 公差、频偏容限、64 口板长上限或实物的通用密格精度。若转入实物确认，应先确定 p 和 q 的边界、桥的实际声明、非互易上游与三臂联用的额外标定量，并在取得任何 DUT 参考曲线前冻结新器件的模型选择和拒发规则。
