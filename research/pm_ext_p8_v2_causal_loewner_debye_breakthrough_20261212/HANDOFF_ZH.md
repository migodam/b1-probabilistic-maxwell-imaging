# P8-v2　复算与后续研究交接

[研究报告](index.html) · [理论与反例](theory.html) · [图册](atlas.html) · [三维剖面](viewer.html) · [版本与数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p8-v2-causal-20261212)

2026-12-12。工作从[实验手册](../experiment_handbook/index.html)、[母文 V8](../port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md)、[P8 首轮报告](../pm_ext_p8_causal_loewner_debye_20261212/index.html)及其[理论](../pm_ext_p8_causal_loewner_debye_20261212/theory.html)开始。目标是同时解决三臂校准的格间伪峰和多频三维成像的色散、离散混淆。原请求保留在项目工作区，本轮公开的判断条件见[主协议](FREEZE_ZH.md)。项目原作者 Zheng Huijie。Astra 负责物理假设、新网表、独立评分与判读，Sol 分别实现 A 估计、B 采集和反演。程序隔离属于同一项目内的盲测。发布后所有对象、方法结果和隐藏波均已曝光。

## 1　最短复算路径

取 Release 附件 [pm-p8-v2-replay-20261212.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-ext-p8-v2-causal-20261212/pm-p8-v2-replay-20261212.zip)，保留其中的 `research` 和隐藏目录 `.artifacts`。Git 源码快照不含全部波与预测。解压后的根目录执行

```bash
p=research/pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$p/requirements.txt"
bash "$p/reproduce.sh" replay
bash "$p/reproduce.sh" plots
```

`replay` 读取已经封存的解与 32³ 后读出，重算三臂原波筛选、分式、Hankel、14,001 点、真极点、连续带上界、三维预测目标、留出和三场指标。它检查封存与双精度重放的差异，不重跑优化。可单用 `a` 或 `b`。`plots` 从已有结果生成 PDF、PNG、离线交互切片和中文 HTML。数值表的计时字段会随本地重放更新，请在解压副本运行。报告和图注保留本次正式批次的科学判断。`viewer.html` 在支持原生 deflate 解压的浏览器直接打开，公式版页面使用 MathJax，离线也可读 Markdown。

## 2　独立重解和从头生成

```bash
bash "$p/reproduce.sh" controls
bash "$p/reproduce.sh" audit "$PWD/cpu-audit"
bash "$p/reproduce.sh" full "$PWD/rebuild"
# 如需全 CPU 的异机重解，另选空目录
DEVICE=cpu bash "$p/reproduce.sh" full "$PWD/rebuild-cpu"
```

- `controls` 从已保存的开路 S 重算色散、离散、2×2 及共同界面对照，还重算信息矩阵、局部导数、独立平滑样本与已知区域权重的条件下界。它不改变提交的材料解。
- `audit` 复制独立目录，保留原提交和原重放目录 `b/readout-reference`，重新从每份介质终点算七频 16³ 复波和 7.2 GHz 32³ 读出。共 384 个频率与终点组合。核在保存时使用 complex64 精度，CPU 复算以 complex128 重建其 FFT、迭代和加载。精度审计不会消除离散误差。
- `full` 在新的空目录只拷资料、代码、冻结网表、原数据和历史开发对照。先产生原 176 及追加 8 份 A 输入，再运行全部 A 方法。B 在本轮设备按 MPS 生成主新波并做 CPU 残差复核，另有 CPU 网格控制、48 组反演、12 组延长、48 组投影预测、96 份 32³ 带外配对与 42 次弱色散两点试验求场。MPS 和 CPU 的迭代顺序、舍入、停止、候选及时间可能不同。中断后在同一重建目录运行 `bash research/pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/reproduce.sh rebuild`，按已完成的阶段和完整文件续作。修改过设计要从新目录开始。不要将新的结果塞入已有封存清单。
- 实验机为 Apple M4，24 GB，macOS 26.6.2，Python 3.12.13，NumPy 2.5.5，SciPy 1.18.1，PyTorch 2.14.0，Matplotlib 3.11.2。[固定版本](requirements.txt)。纯评分不调用 MPS。BLAS 与 FFT 单线程，校准 2 个进程，MPS 主作业串行并遵守项目共用锁。原采集、各逆解、独立核验和绘图计时不同。主机有其他并发工作，墙钟包含调度等待。

## 3　档案与使用边界

制品根目录为 `.artifacts/pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/`。先看方法冻结页，再读相应数组。

|资料|含义与允许用途|
|---|---|
|[A 采集](A_ACQUIRE_ZH.md)、[176 个 ID 与历史来源](evidence/a_observations.csv)|手册族 `p8v2_a_20261212`。o01–o12 是历史 12 件。n01–n10 是本轮新增。版本 clean 带热噪。四次热噪和四种故障来自同一对象，不能跨版本拼接输入。|
|`a/legal/rNNNN.npz`|只含匿名带噪 `legal_raw_wave`。8 个状态、141 个频点、方形复矩阵。匹配板的物理模型沿用母实验。[A 求解冻结](A_SOLVER_FREEZE_ZH.md)|
|`a/predictions`、`a/sealed.json`|每份 NPZ 含各法采样估计、极点留数、X 预测和修正信息，同名 JSON 存所有候选、拒绝和计时。五种有理输出含修正前后系数。[导纳接口](a_model.py)|
|`a/vault`、[新网表](challenge.json)|原目标、背景、外载、干净波、异常频格。只用于生成和解盲后复核。未额外采集密格。|
|`a/plus` 和 `a/fresh`|[解盲后追加规则](A_PLUS_ZH.md)先回放原 176 条，再在单独[新增八件](A_FRESH_ZH.md)的 1× 带噪输入上检验。两份额外封存各自记录触发和成本。追加匿名编号和主批分别从 1 起，须连同目录使用。|
|[B 采集](B_ACQUIRE_ZH.md)、[五法反演](B_INVERSE_ZH.md)、[追加谱先验](B_CONE_ZH.md)|手册族 `p8v2_b_20261212`。d1–d4 重访 P8 的几何，u1–u4 新建。每件训练、H1、H2、H12 四个观测 ID，频率、视图和码均为配对条件。|
|`b/legal`|仅 `design.npz`、各件的 `coded_70` 与 `coded_sigma_70` 进入求解。几何、真物性、实装公差、特殊区和隐藏波在 `b/vault`。|
|`b/trace`、`b/predictions`、`b/sealed.json`|40 个主终点。`b/cone` 按同格式保存八个追加终点。每个 JSONL 记录实际候选、原方程误差、接受、拒绝和停机。`eps` 形状为 7×16×16×16，`theta` 按极限介电、总强度和静态电导排序。|
|`b/checks/factor`、`b/checks/subcell`|不同网格、频带和子格对照的开路矩阵，用于离线材料替换。主批的相同原件已归并到 `b/vault`。|
|`b/readout`|16³ 七频重新求场的 `replay_*` 和独立 32³ 后读出的 `h2,h12`。后者只用封存谱及名义板。用[独立复算](B_READOUT_ZH.md)区分评分稳定性和追加读出。|
|[评分规则](B_SCORE_ZH.md)、[独立检查](verify.py)|原生波、基线后投影、材料三场、支撑、量级与代价分开。统计单位是网络或体模。未用交叉验证或学习标签，分区不得当独立患者。|

附带父项目代码和数据只为自包含复算。明细见 [bundle.py](bundle.py)。本轮新数据、算子和适用条件由 [register.py](register.py) 加入[实验手册](../experiment_handbook/catalog.html)。原版数据不改写。研究用频率和组织物性来自物理合成，不提供诊断、疗效或器件合规证据。

## 4　追加对照、证据和下一轮

|入口|用途|
|---|---|
|[A 全部结果](A_RESULTS_ZH.md)、[扩阶决策](evidence/a_fit_plus_decisions.csv)、[独立八件编号](evidence/a_fresh_ids.csv)|只有最后的八件对追加规则保持首次曝光。主批的八次换模全属于同一件 n10。主批和追加八件有重名匿名编号，需保留目录。|
|[B 全部结果](B_RESULTS_ZH.md)、[物理核验](B_VALIDATION_ZH.md)|区分原生盲波、已知真谱替换、空间误差、后处理读出。不得将 H1、H2、H12 计成三个样本。|
|[预算敏感性](B_BUDGET_ZH.md)、[延长预测](b_long.py)|`b/long` 的 12 份在原 d1、d2 终点上各续 78 次。与其余六件不同预算，不能替换主表。|
|[事后因果谱投影](B_PROJECTION_ZH.md)|`b/projection` 含 48 份新增波。用同一 13 ps、双极或谱先验比较六频联合估计和事后换算，不能混入主波指标。|
|[可表示的最小误差](spatial_bound.py)、[时间质心](evidence/b_relaxation.csv)|从六频材料图诊断全局线性换算的极限。允许读取真值。非零覆盖以弛豫强度加权。|
|[两点反例](B_PAIR_ZH.md)、[解析界](THEORY_ZH.md)|`b/checks/paired` 含 3 种空间尺度、每种两套无源介质和七频 18 口 S。通过实际 d4 开关加载，原始网表不变。这些不是新增八件之内的独立体模。|
|[细网读出分解](B_TRANSFER_ZH.md)|`b/transfer` 保存 48 个同材料的 32³ 复制及界面读出配对。96 个原始 S、H2、H12 和计时只供事后机制判断。|
|[独立核对](supplement_checks.py)|从原预测复算延长和事后投影的盲波。从两点 S 矩阵经另一种加载重新求分布距离。检查三场投影的正交分解。|

各项可从解压包单独复算。在研究子目录运行

```bash
python a_plus_replay.py
python score_plus.py
python trigger_sensitivity.py
python score_long.py
python b_projection.py --check-only
python score_projection.py
python two_point.py
python spatial_bound.py
python supplement_checks.py
python regional_wins.py
python readout_summary.py
python score_transfer.py
```

**保留的失败。** 预定 Minimal 的 n10 为 2.039%，承诺低于 2% 的条件不足。修订规则在独立 f05 上对门限敏感。n04 无人为异常仍有错误局部根。三维联合 TV 提高了复波预测，但 d4、u4 的强度与电导失真明显。双极对两基线原生双胜 8/8，原生双胜和三场全胜 5/8，绝对 30% 门 0/8。加入内部与特殊区三场要求只剩 2/8。直接换成 32³ 界面读出后，48 份带噪和洁净主动口 H2 均变差。核验某个数字时应先找对应组、对应解和相同预算。

**可继续检验的主张。** 校准需要独立实物谐振器，优先跨越弱留数门、观测 C 以外的故障并预留加密扫频。成像需要增加独立空间信息或明确限制目标空间类。可先做训练端显式界面更新与同预算无界面更新的对照，保持 32³ 独立生成，并再选一个更细参考检查界面和频带差。新实验须另建未曝光几何。对弱材料应同时展示均匀变化的正对照和交替细块的失败率，不能只报总体体积。

## 5　复现核验和保存范围

本轮先在隔离目录重新生成 A 主批的 176 个训练输入，与既有带噪数组逐元素相等。随后用自包含目录独立完成 A 主批与追加评分、材料和区域信息诊断、全部常规对照及 B 的训练目标和原生评分。用另一套内积实现和 70 位运算核验临近实轴的极点组。另用原 S 的 Schur 加载复算两点反例，在 15 个分组上与完整线性加载的距离和概率一致。对 144 个空间投影项独立检查 QR、SVD 与正交分解。交互剖面在本地浏览器切到 u4、7.2 GHz 虚部，八个中心读数与阵列逐项一致。

复现说明区分三类开销。原始实验有实测墙钟和 CPU 记录。另做 96 次 32³ MPS 求场，在不改估计的条件下隔离网格与界面。墙钟 519.60 s，进程 CPU 63.09 s。评分后用实虚部分开重算 192 组指标、576 个误差平方分解，并在隔离副本再次执行 B 评分与核对。评分端回放只读取原终点。独立 CPU 冷求场检验原方程解与读出，不能替代重新优化。未在第二台机器从空目录完整重复全部 MPS 优化。算法、物理验证与冻结时序以各章说明为准。程序中的断言是数值检查的一部分，请保持 Python 默认断言启用。

保留研究目录、同名制品目录的 `a/`、`b/`、版本化 Release 和本机压缩包。它们包括失败方法、原始匿名输入、离线材料和成本记录。只有本次生成的环境、重复的隔离测试副本、缓存和临时站点工作目录可在归档后回收。Python 环境可以由本页第 1 节建立。两份临时工作副本可分别用 `python bundle.py --clean 空目录` 和 `python bundle.py --stage 空目录` 再建。没有改动历史观测或清除其他任务工作区。
