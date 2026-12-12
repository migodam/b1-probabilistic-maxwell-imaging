# P8 交接与复算

[中文报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/pm_ext_p8_causal_loewner_debye_20261212/) · [图册](ATLAS_ZH.md) · [交互剖面](viewer.html) · [可引用版本](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p8-causal-20261212) · [下载数据与复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-ext-p8-causal-20261212/pm-p8-replay-20261212.zip)

2026-12-12，Inv_SLAM。版本 `pm-ext-p8-causal-20261212`。从[原问题](TASK_RESUME.md)、[物理主张](CLAIMS_ZH.md)和[冻结协议](FREEZE_ZH.md)进入。母稿为项目内 `research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf`。复现包保留计算所需的旧版源文件、带噪观测、设计和结果，未附母稿或整套历史工程。

## 1　判读与版本

- A 使用共享极点 Vector Fitting、原波 GLS 度量、Hamiltonian 穿越检查与正实修正。初始 0–8 阶 11/12，追加扩阶 12/12。**扩阶在看过初始的合法拟合残差后、读取本轮评分真值前写定**。另三组已有噪声观测按同一规则也各过 12/12。12 件对象来自原研究，重复不增加对象数。格间虚假窄峰和一次第三臂全拒均保留。
- B 每件在 24³ 生成，12³ 求解。固定 13 ps 的单极 Debye，使用实频延续。四个带内频率与两只未见探头形成 H1，4.6 GHz 的主动口构成 H2。4 件相对独立法均双胜，相对常复仅 d2 双胜。三场仍不能分清。没有拟合自由弛豫时间、Cole–Cole 指数或复频合成观测。
- 主预算和追加预算分别为每件每法 72、再加 72 次频点试探。[追加阶段](B_EXTRA_ZH.md)在主评分之后进行。无留出择优。两端点均按预算封存，不能声称收敛。全部为数值合成，校准板和成像阵列分开验证。

## 2　在解压根目录运行

请保留隐藏目录 `.artifacts` 和 `research` 的相对位置。用 Python 3.12 创建独立环境。A 首轮在 Python 3.13，B 和独立目录复核使用 3.12，依赖见[版本清单](requirements.txt)。

```bash
p=research/pm_ext_p8_causal_loewner_debye_20261212
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r "$p/requirements.txt"
bash "$p/reproduce.sh" replay
```

[统一入口](reproduce.sh)按下列范围运行。复算会在当前副本更新相应的表、图和日志，保留原始归档即可对照。三维程序使用 CPU。脚本将 BLAS 线程限制为 1。

|命令末项|范围|
|---|---|
|`replay`|从 A 已存模型复算格间与噪声重复，重建 Fisher 信息，核对两轮 B 封存与留出表，从原数组核对 A 的 144 个最坏值和 B 的两轮主评分|
|`audit`|包含 replay，另算 B 互易链式切线、总目标方向导数，以及 24 份预测的 120 个频率状态。独立用 16 口装载线性方程重构主动及探头波，复用同一 VIE 核|
|`plots`|从当前证据重画所有 PNG、PDF、交互剖面和中文页面。交互图的数组内嵌，正文公式在浏览器中加载 MathJax|
|`full`|将必要源文件和输入复制到空目录，重做校准、36 份重复、四件采集、两轮反演、离线对照、复核与制图。不会挑选表现更好的预算端点|

如需从原观测独立开始，另给一个全新目录的绝对路径。这个模式不带入本次封存的预测。A 的旧 `matched.npz` 仅用于评分时核对两种基线。A 的局部阶段写临时 pickle，后续阶段只应使用该次运行刚生成的缓存。发行包不分发 pickle。

```bash
bash "$p/reproduce.sh" full "$PWD/p8-independent"
```

## 3　数据流与可核查边界

以下运行路径相对于 `.artifacts/pm_ext_p8_causal_loewner_debye_20261212/`，表和脚本相对于本报告目录。

|输入与产物|读取范围与对应代码|
|---|---|
|A 初始 12 个完整 ID|[输入合同](A_FREEZE_ZH.md)对应旧审计的 `b_regime3/cases/<ID>/raw.npz`。拟合只读 legal_raw_wave。原始问题归属修订见[方法](A_METHOD_ZH.md)|
|`a/seal`、`a/extended`、`a/scores`|[逐频、频带与 VF 驱动](a_run.py) · [正实修正](a_vf.py) · [候选记录](evidence/a_candidates_extended.csv) · [离线评分](a_score.py) · [密格重放](dense_audit.py)|
|`repeat/legal`、`repeat/predictions`|[三次重复的来源和数组下标](evidence/repeat_sources.csv) · [重复协议](REPEAT_ZH.md) · [估计与计分](repeat.py)。归档将需要的 36 份波分别保存，不依赖 P4 的完整数据库|
|`b/legal`、`b/vault`|[物理模型](b_model.py) · [独立采集](b_acquire.py)。前者只含设计及四件带噪训练波、噪声尺度，后者含真材料、实际公差、洁净波和隐藏观测|
|`b/predictions`、`b/trace`、`b/sealed.json`|[主求解](b_fit.py) · [封存](b_seal.py) · [评分](b_score.py)。先全数预测后离线解封，训练和评分由代码路径分离。数据现已公开，后续使用应登记曝光|
|`b/extra`、`b/checks`|[追加预算](b_extra.py) · [常复替换、欧姆替换与双网格](b_control.py) · [物理导数](b_check.py) · [优化器导数](b_opt_check.py)|
|`evidence`、`figures`|[实秩与信息界](fisher.py) · [原数组验收](verify.py) · [验收数值](evidence/replay.json) · [校准制图](a_figures.py) · [体模制图](b_figures.py) · [交互剖面生成](viewer.py)|

手册观测族为 `pm_p8_rational_20261212` 和 `pm_p8_debye_20261212`。B 的完整 ID 按 `pm_p8_debye_20261212_{d1,d2,d3,d4}_70_{coded,h1,h2}` 展开。算子项为 `p8_positive_real_vf_20261212` 与 `p8_debye_maxwell_20261212`。[登记脚本](register.py)供维护手册时使用，复算无需改动手册。

## 4　费用、限制与接续

A 的 1× 采时合计是 41.088 s 的硬件模型值。[逐件计算成本](evidence/a_objects.csv)独立统计。三组共 36 份重复估计使用两个进程，墙钟约 197.25 s。B 每件训练采时模型 48 s，主批四进程墙钟 152.77 s，追加三进程 176.20 s。离线真值替换另用墙钟 54.24 s，CPU 26.49 s。[主预算](evidence/b_scores.csv)和[追加预算](evidence/b_extra_scores.csv)保留每件的停机原因、频率试探、原场重解和预测成本。并发、解释器和数值库会影响墙钟与低位数值。

本轮已在隔离副本执行 replay、audit 和 plots。完整生成流程的各阶段均已实际运行，未在新目录把 full 这一条长命令从头再跑一次。保留带噪波、真值、轨迹、封存解、源代码与复现包。临时求解缓存、母稿抽页及隔离测试副本可重新生成。下一轮优先用未曝光的高 Q 负载做格间实测，在三维上先降低正演网格误差并增加独立空间观测。原结果不足以证明任意带宽下排尽伪根或三场定量可辨。
