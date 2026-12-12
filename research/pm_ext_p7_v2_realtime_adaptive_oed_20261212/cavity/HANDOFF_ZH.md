# 高 Q PEC 分项的复现与验收

[实验结论](REPORT_ZH.md) · [方法](METHODS_ZH.md) · [原冻结](FREEZE_ZH.md) · [扩池冻结](expanded/FREEZE_ZH.md) · [粒子冻结](ensemble/FREEZE_ZH.md) · [复现脚本](reproduce.sh)

## 当前状态

数据族为 `pm_p7v2_sparse_pec_20261212`。Inv_SLAM 于 2026-12-12 独立生成 qsp01–qsp10。10 件是统计单元，合成单频 PEC 波和母研究的四频开放域不能合并。主表的 460 个非先知预测在 18:47:30（新加坡时间）完成封存，随后才取目标真材料做 80 条先知振幅上界和选码。全体 540 个材料及双留出预测封存于 18:49:03，数值消去单点复算另封于 18:49:28，留出评分于 18:49:30 开始。追加的 200 条是已经曝光的十件材料上的机制检查。

|面板|带噪采集数|直接判读通过 KKT|首次统一二阶续算数|保留的未达|
|---|---:|---:|---:|---|
|主面板及其预设压力与先知|540|539|8|QSP03，80 dB，24 码流水|
|6553 池|80|80|2|无|
|544 同增量核串行|20|20|0|无|
|静态删反馈、路径反事实、粒子|100|99|2|QSP03，80 dB，粒子流水|

四表均用盒投影梯度 ≤10⁻⁴，并用父端口接口独立复算。上表“直接判读”含已预告的二阶续算。738/740 通过，两条额外数值检查保留首表失败并补足独立通过的终局。[原表数值消去](roundoff_delta.csv)与[粒子稳定差分](ensemble/stable_delta.csv)分开报告。主证据文件位置如下。

|用途|表和检查|
|---|---|
|544 主表及压力|[540 次](objects.csv)、[660 轮](rounds.csv)、[验收](score_checks.json)|
|扩池及同核|[80 次](expanded/objects.csv)、[新 20 次](expanded/fast544.csv)、[280 轮](expanded/rounds.csv)、[验收](expanded/audit.json)|
|删反馈及粒子|[100 次](ensemble/objects.csv)、[180 轮](ensemble/rounds.csv)、[验收](ensemble/audit.json)|
|可达上界|[枚举排名](top_codes.csv)、[跨物体汇总](hardware_upper.csv)、[最强码直接求解](field_checks.csv)|
|实时压力|[同前缀随机交叉](timing_replay_summary.csv)、[主机节拍](host.csv)|
|图件|[物理上限](headroom.pdf)、[时钟](latency.pdf)、[场与方差](fields.pdf)、[三向切片](slices.pdf)、[反馈贡献](feedback.pdf)|

## 独立重放

[本轮附件页](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p7-v2-realtime-20261212) 的闭腔文件名为 `p7v2_pec_evidence.zip`。项目工作区本地位置为 `.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity/p7v2_pec_evidence.zip`。压缩包提供必要父算子、源码、精确测量、全精度空场缓存、终局每次试步、双留出预测和原始封存证书。只省去可由原物理完全重建的大型细格场和粒子波缓存。无需另行下载父轮测量或使用 GPU。使用 Python 3.13 和 [依赖版本](requirements.txt)。

将 ZIP 解压到一个新目录，从解压根执行。脚本会先在新结果目录内建立工作副本，自动清除该副本，保留原始签名不变。

```sh
Q=research/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity
python3 -m venv .venv
export P7_PYTHON="$PWD/.venv/bin/python"
"$P7_PYTHON" -m pip install -r "$Q/requirements.txt"
"$P7_PYTHON" "$Q/bundle.py" verify .
sh "$Q/reproduce.sh" replay evidence rebuilt
```

在完整工作区可直接用以下入口，结果写到单独的新位置。

```sh
Q=research/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity
W=.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity
export P7_PYTHON="$PWD/Gaussian/.venv_nn/bin/python"
sh "$Q/reproduce.sh" replay "$W" "$W/rebuilt"
```

`replay` 固定原始码号、驻留、机器时钟和实际带噪波。首先核对哈希，再重算细格加载场与 6561 状态上限，重算所有采集、终局梯度、训练波、H1、H2，核验扩池全部 280 轮及粒子 180 轮的选择，并生成图表。从头重建 512 个粒子的非线性波时使用包内 `ensemble/dictionary.npz` 的参考模式坐标，避免不同 LAPACK 实现的特征向量符号影响比较。若只想测量当前机器时延，用 `time` 模式另存重放结果。该模式对 660 个主决策的已见前缀各做三次随机顺序比较，并按原节拍运行两个真实接收线程回放。主机休眠模拟的是仪器等待，无法测得物理 PCB 延迟。

已经在独立目录中用包内代码和归档测量执行一次 `replay`。740 条采集的训练波、拟合波和双留出复算最大绝对差均为零。38 张表中，3 张时钟重放表沿用原记录，34 张逐字节重现，余下一张 [field_checks.csv](field_checks.csv) 只有重新求场的秒数变化。5 张 PNG 均逐字节重现。这一检查在同一 CPU 和 Python 环境完成，不等于异构机逐位相等。

## 从头生成

给新数据和结果路径，不能把已有输入或已封结果作为原地输出。

```sh
Q=research/pm_ext_p7_v2_realtime_adaptive_oed_20261212/cavity
sh "$Q/reproduce.sh" fresh fresh_data fresh_results
sh "$Q/reproduce.sh" time evidence fresh_timings
```

`fresh` 重新生成空场缓存、几何、容差、真网络及热噪方向。逐例实测策略开销，按新的有效驻留形成训练波，重跑全部 740 条采集、求解及核验。固定静态路径可对照原方案。串行在机器负载和库版本变化时会有不同的决策时长、热噪和材料终点，不能要求新扫描逐位等于归档扫描。单算子限制为单线程，终局队列并发上限为两进程。在 M4 上原 460 例终局队列首次执行约 339 秒，80 条先知约 59 秒，不含统一续算、后续面板和独立重放。至少为数据、缓存及复算保留约 1 GB 空间。原始计时见 [fit.json](fit.json)、[oracle_fit.json](oracle_fit.json) 和[逐件记录](objects.csv)。

## 数值文件及物理核验

压缩包内数据根为 `evidence/`，完整项目内对应上述 `$W/`。以下均相对该数据根。

- `instrument/qsp01.npz` 只供采集器生成已授权码的训练波，包括实际 S、RLC 偏差与标准化槽噪声。`vault/qsp01.npz` 是连续几何、粗细真值和留出真实波。闭环策略及反演不读取材料库。
- `public.npz` 为 544 码号、名义 Γ、空场 J、逐码列范数、先验、静态设计与空场参考。每个高 Q 候选有八个三态开关。K=24 机械上限不允许重复码。`prediction_geometry.npz` 只有预测留出所需的几何、空场和端接。
- `scans/qsp01__s70__k24__serial.npz` 含 `code_ids,codes,train,dwell,sigma,thermal,means,variance,weight,receipt,decisions`。整数码号是各自候选池零基行号，`codes` 是物理三态向量。其余面板分别在 `expanded/`、`fast544/`、`ensemble/` 子目录。全局观测标识以前缀 `v2_expanded__`、`v2_fast544__`、`v2_ensemble__` 区分同名会话。
- `predictions/` 中 `x,S,pred,h1,h2` 是一阶目标的材料、训练 S、拟合波和留出预测。`trace` 列依次为累计时长、总目标、加权数据残差平方、KKT、接受标志、线搜索比例、内层步数、阻尼、步幅。内层负值表示退回有界 L-BFGS。`trials` 是各次实际测试的体素数组。256 次触限重跑 1024 次时，后一次包含相同前缀，首次运行开销计入 `fit_s` 并由 `recheck_trials` 标识。
- 未达者的同目标续算存于 `continuation/`，优先于原预测。主表原失败另见 `roundoff/`，粒子失败另见 `ensemble/stable/`。这些补充终点和对应表独立保存。
- [local_metrics.py](local_metrics.py)在非先知封存后用物理体积方程重建真场，调用 [envelope.py](envelope.py) 穷举单频全部 3⁸ 种反射负载，并通过 `loaded_volume` 把每件的振幅峰值码和匹配波峰值码直接放入体积方程。单独重算用 `"$P7_PYTHON" "$Q/local_metrics.py" <数据副本目录>`，产生 `diagnostics/qsp01.npz` 等文件。每件的 `all_fisher` 与 `all_signature` 长度均为 6561，排序及归一化见[方法](METHODS_ZH.md)。[poles.py](poles.py) 则在相同模态密度下验证三个匹配极点。

## 代码来源与会话边界

P7-v2 使用 Inv_SLAM 既有 [PEC 几何](../../port_maxwell_highq_parasitic_20261209/geometry.py)、[端口网络](../../port_maxwell_parasitic_ceiling_break_20261209/network.py)、[P7 端口切线与贪心](../../pm_ext_p7_adaptive_codebook_20261212/cavity/core.py)。包内 `SHA256SUMS` 对所需版本逐文件签名。闭腔研究未读取新开域盲测数据。原研究目录与旧数据只读。所有观测都是数值模拟，未测量实际装置。原始一阶收敛、时钟超标和各补充试验的暴露史均在受试结果中保留。
