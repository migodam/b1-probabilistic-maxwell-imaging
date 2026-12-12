# P6　数据、复算与研究交接

[中文主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [材料谱与切片](explore.html) · [固定版本源码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/pm-ext-p6-mom-tcm-vsie-20261212/research/pm_ext_p6_mom_tcm_vsie_20261212) · [完整复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p6-mom-tcm-vsie-20261212)

**接续判断**　原 V8 的 16.35 dB 和 33 维来自两组条件。新 RWG 装置在首返回波相差 0.013 dB 时将可检测方向从 29 增至 67，六件材料误差均降，六件留出端口均差。标定球配平和更细参考格保留了这一现象。可沿用加载模态与场积的代数判据。联合成像优越性未通过。

## 怎样重放

下载 Release 所附 `pm-ext-p6-mom-tcm-vsie-20261212-replay.zip`，解压后从保存有 `research` 的目录进入。也可从上述固定版本的项目根进入。默认操作只读已存数组。计算用 macOS M4、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、threadpoolctl 3.7.0。网页生成另用 Markdown 3.8.2。全量重放需要 C++17 编译器，可由 `CXX` 指定，首次求场时在副本下编译。以 POSIX 终端运行。

~~~bash
cd research/pm_ext_p6_mom_tcm_vsie_20261212
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHON="$VIRTUAL_ENV/bin/python"
sh reproduce.sh --verify
sh reproduce.sh --full
~~~

[统一脚本](reproduce.sh) 默认把全量重放放在项目的 `.artifacts/pm_ext_p6_mom_tcm_vsie_20261212/replay.XXXXXXXX` 新目录。也可在 `--full` 后给可写的输出父目录。只传入代码、码表、母材料和两支已有观测。脚本串行限制 BLAS 线程，不覆盖发布结果。复算的材料、波、图和交互页在所打印路径下。球支线在副本中用符号链接访问归档输入。不同线性代数库会改变临界奇异值、简并基、停止步和墙钟。读图与复核以发布表为准，保留本机重放的变化。

- `--verify` 由[重评分程序](verify.py)从复场乘积、空场阻抗、降噪前后波和逐件材料计算主谱及配对误差，复查合计 180 个端点、旧腔 86 与 53、PEC 互易及独立 Mie 散射。球支线另从已有预测重评 36 个最终解和 1512 个起点的入选规则。
- `--full` 从精简输入重算 V8 旧腔对比与删模，重评分 48 个原反演端点。逐级执行 PEC、裸腔、选型、建模、特征值、极点、带噪采集、反演、标定与网格对照，另以完整端口模型重算全部 96 个主端点的波，再重跑球支线。主档的[复波重放结果](data/verification.json)记录最大差、逐件改善数与删一件后的差值中位数。180 个端点包括 96 个主拟合、6 个补充标定、60 个预算或点源对照、18 个加密反演。
- [网页生成器](render.py) 可在原报告目录以 `python render.py` 生成主报告与各附页。交互页由 `python explore.py` 从数组生成，所有图形数据内嵌。用浏览器直接打开即可。正文公式用 MathJax 展示，离线可读 Markdown 公式。
- 原始历史提取入口 `legacy/extract.py`、`legacy/check_per_mode.py`、`inversion.py extract` 依赖两套旧工程及其工作目录。完整包已经保存精简输入，无须执行提取。去行重装历史算子的[独立检查](legacy/results/modal_validation.json)单独保留。

## 数据身份与访问界限

母稿为 Zheng Huijie 的 `research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf`，页 11、16–17。前序研究为 [V6.1 高 Q 腔](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_highq_parasitic_20261209/) 与 [V7 协同设计](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_info_cavity_codesign_20261210/)。[旧腔分支](legacy/LEGACY_ZH.md)保留 [144 条旧观测关系](legacy/inputs/observations.csv)。原波没有新装置的金属电流，P6 以原六件合成材料生成新复波。几何、噪声和预算均为配对条件。已曝光材料未作独立盲测，没有训练或数据驱动交叉验证。主线用正时谐，历史和球支线保持各自的负时谐。不能混用波的符号。

|资料|可用范围|
|---|---|
|[原始冻结](FREEZE_ZH.md)、[追加对照](EXTRA_ZH.md)、[历史复核](legacy/FREEZE_ZH.md)、[球面约定](surface/FREEZE_ZH.md)|分别说明何时看到了哪些结果。事后标定不能替代原主布局|
|[P6 的 96 个观测 ID](data/observations.csv)|手册族 `pm_p6_rwg_20261212`。六件各含五个 6³ 布局、三个 8³ 布局，分别列拟合和留出|
|[码表](data/codes.npy)、[四装置](data/fixtures.json)、[补充装置](data/calibration.json)|加载顺序按主动口列表、其余口升序。首返统计全块。拟合使用逐码主动上三角|
|`data/*_legal.npz`|在线允许带噪 `y`、原空场、布局与码，主拟合仅从测量读 `y`。每行 200 个复数。噪声种子 6121206|
|`data/parents.npz`、`*_score.npz`|生成与离线评分。真值侧 6³ 生成、12³ 评分。`held` 是 36 个清洁复波，`raw` 是带噪留出，`held_empty` 是对应空场|
|`*_grid8.npz`|8³ 事后重放归档同时有清洁与带噪量。在线拟合仅接触 `y`，不能将文件整体提供给待测算法|
|`surface/archive`|沿用 PDNI 原 12 个已曝光偏心介质球。`test` 下拟合，`score` 下离线评分。[球面结果及限制](surface/SURFACE_ZH.md)|

**纠错记录**　预扫单位入射波电流少了 $\sqrt 2$，在采集新目标之前已按相同搜索规则重跑。延长预算的标定臂最初误用了没有主动补偿的空场，已按原封存预测重评。两批早期表在 `data/pre_fix`。复电流矩点模型的无源性失败保留在[原空场](data/empty.csv)，另给[实矩配平](data/passive.csv)。主拟合的[耗时与停因](data/fit_log.csv)、[原逐件表](data/scores.csv)和[加密得分](data/finer_scores.csv)可交叉定位。

## 恢复及下一项可反证试验

本轮重建所需数据全部位于研究目录。历史冻结档按原项目保留。主运行下的金属预建缓存由 `fixtures.py` 产生，单次优化分片已汇为 `data/*_pred.npz`，复算副本与临时编译库可重建。P6 无硬件采集或在途训练。归档支持的是光滑球的辅助源散射、平片物理电流的网格检查、球形先验双流法和有限带的合成 VSIE。各自的精度适用范围见 [PEC 检验](PEC_ZH.md) 与[理论](THEORY_ZH.md)。

下一项能区分的解释是，内移提高了局部材料灵敏度，但主动上三角和留出子块照亮的材料区域发生分离。宜在新物体曝光之前固定一组跨布局不动的外部见证端口，把对它的预测误差、目标差分水平和模型地板同时列为判据，再换一批独立介质。当前六件的留出位置随布局改变，无法单独判定是照明覆盖不足、模型偏差还是非线性求解误差。
