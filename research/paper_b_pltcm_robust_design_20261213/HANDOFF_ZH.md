# Paper B 实验交接与复算

[主报告](REPORT_ZH.md) · [点评整理](REVIEW_ZH.md) · [逐行推导](THEORY_ZH.md) · [交互看图](explore.html) · [固定版本代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/paper-b-pltcm-robust-20261213/research/paper_b_pltcm_robust_design_20261213) · [复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-b-pltcm-robust-20261213)

## 1　最短复核路径

下载复算包并保留 `research` 下的两个同级目录。`paper_b_pltcm_robust_design_20261213` 包含本轮数据和脚本。`tap_tcm_hardware_codesign_flagship_20261213` 是父研究，提供有限带与腔体 RWG 核、反演、标准件、材料、既有噪声及端口波。无需私有会话、原稿文件、在线服务或 GPU。中文正文在 Markdown 和 HTML 中均可阅读，离线无 MathJax 时可读 Markdown。交互图的数组和脚本全部内嵌。

在本轮目录运行。实跑平台为 Mac mini、M4、24 GB、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。C++17 用于 Galerkin 积分核。数值实验采用双精度，每个进程 BLAS 单线程。Linux 具备动态库分支，未在该平台重复测量。

~~~bash
python3 -m venv /tmp/paperb-env
export PYTHON=/tmp/paperb-env/bin/python
"$PYTHON" -m pip install -r requirements.txt
bash reproduce.sh --witness
bash reproduce.sh --verify
~~~

- `--witness` 不需要重做体积正演。读取高保真阻抗、标定球、计划、三份证书，直接核对 18 套双配平与全态余谱最大值。可用 [verify_b.py](verify_b.py) 检查算法。式中的 $X,D$ 是共同试探矩阵，与逆解初值无关。
- `--verify` 在新缓存上完整实跑。除上述复核，独立从各 12 口矩阵生成主动差分，重加逐实轴噪声，核对原目标残差、每件材料、清洁 H 和 O。依次复核软权、已知球初值、第二批装配、跨腔整数证明、难分对和投影分支。[本轮数值复读输出](data/replay.txt) 含被复现的旧分解故障示例。该示例的误差属于故障路径，不是正式证书残差。
- `--figures /绝对路径/新图目录` 从保存数组重画主图与交互体视图。三个专题提供独立图与复算入口。
- `--all` 在新的独占目录重算长流程，保留父实验和本轮对照输入。建议在外置盘预留 15 GB 以上，机器紧张时减小并发。全流程按阶段执行过，分支调度并行并复用完成项。未把合并命令再从零串行跑一遍。浮点库、编译器和局部优化器的差异可能改变贪心顺序或迭代停止点。

~~~bash
JOBS=2 bash reproduce.sh --all /absolute/path/paper-b-rerun
bash bounds/reproduce.sh --verify
bash pairs/reproduce.sh --verify
bash projection/reproduce.sh --arrays
~~~

全流程分阶段按 [总入口](reproduce.sh) 顺序执行。主设计阶段以 `PB_OUT` 为数值输出，以 `PB_SCR` 为可重建缓存。投影分支的 `P6_SCR` 与主实验分开，`PB_PROJ` 指向它，`PB_PROJ_DATA` 指向该分支输出。延续单个中断阶段时沿用相同输出根和同一布局，不改变模型后继续读旧缓存。若换设备、单位或候选种子，请为该实验新建目录。B3 首个配平随机对照由 [存档几何与码表](pairs/inputs/matched.json) 指定，用于防止重跑时改变统计对象。

## 2　哪些数据可以进入求解器

[父观测 498 条](data/parents.csv) · [本轮 778 条](data/observations.csv) · [实验手册](../experiment_handbook/index.html)。作者项目生成并公开首批 `tap13_01` 至 `08` 及确认批 `confirm13_01` 至 `08`。新生成的布局和装配已用于本轮判读。未经重新冻结的后续试验不得将这些材料称作未曝光确认。

|范围|数据与合法输入|离线评价和恢复|
|---|---|---|
|名义两批 128 + 40 条|`data/legal/new` 和 `confirm`，每个布局的 `y[j]` 含四频各 20 码、四口上三角 10 个复波|`data/waves` 或母研究 `data/offline/waves` 的 16³ 阻抗仅供模拟和核验|
|同格装配 384 条|`data/legal/条件/布局/编号.npz` 的 `y[0]`，与名义第一批共用噪声方向|`data/stress` 的位姿、电路和真阻抗只供离线使用|
|跨格装配共 56 条|原 S2 的 `projection/data/lots/legal.npz` 八件，另有 `data/transfer/legal` 六种新计划的 48 条|八个标准化装配方向与第二批一一配对。S2 复用完整网络，主动读出重新生成|
|有限对 170 条|17 对公开构造，给定二选一备选，允许选码|`pairs/data` 的原波、双端阻抗、方向、交叉读数、迭代历史和误差证书|

同一编号、装置、条件的不同反演权重和初值共用同一测量。无任何一次把离线评分用真值、投影材料、留出或真实装配用作估计输入。标定球为已知标准件。未使用内容相似的其他论文测量。

## 3　脚本与结果的对应关系

|阶段|计算入口|结果|
|---|---|---|
|几何、晋级与计划|[采样与指标](common_b.py) · [粗筛](pool_b.py) · [晋级](promote.py) · [刚体块复用](fast.py)|[抽样池](data/pool.csv) · [晋级记录](data/trials.csv) · [主池](data/balanced.csv) · [计划目录](data/high/)|
|历史候选和选择敏感性|[换分解复核](check_design.py) · [历史重放](literal.py) · [修复可行性](rescue.py) · [模态复算](modal_retest.py)|[旧定义复算](data/legacy.csv) · [补充计划](data/literal/plan.json) · [模态参与率](data/tcm.csv)|
|误差切线及全码上界|[反设计](rugged.py) · [上界](joint_bound.py)|[17 套比较](data/robust.csv) · [选型](data/stress_picks.json) · [证书矩阵](data/joint/)|
|原始反演|[模拟](acquisition.py) · [装配生成](stress_gen.py) · [估计](fit_b.py) · [计分](score_b.py)|[主表](data/samples.csv) · [延长结果](data/continued.csv) · [预测复波](data/reads/)|
|同波交叉与初值补充|[软权](cross_fit.py) · [配对](cross_score.py) · [球初值](start_fit.py) · [离线方向](start_score.py)|[软权](data/cross/samples.csv) · [门控](data/cross/gate.csv) · [起点](data/starts/samples.csv) · [方向检验](data/starts/diagnosis.csv)|
|跨格装配|[生成](transfer_gen.py) · [拟合](transfer_fit.py) · [评价](transfer_score.py)|[分组](data/transfer/summary.csv) · [逐件](data/transfer/samples.csv) · [延长](data/transfer/continued.csv)|
|专题|[跨腔](bounds/BOUNDS_ZH.md) · [非线性两点](pairs/PAIRS_ZH.md) · [原计划装配](projection/PROJECTION_ZH.md)|各自的 `data`、`reproduce.sh`、冻结条件与核验程序|
|展示与登记|[设计图](graphics_b.py) · [成像图](outcomes.py) · [交互](viewer.py) · [报告](render_b.py) · [手册](register_b.py)|[主图 SVG 与 PDF](figures/) · [可旋转体视图](explore.html) · [逐件观测索引](data/observations.csv)|

`data/fits` 保存每件最优原目标材料 `x`、四频 12 口阻抗 `z`、白化主动残差 `raw`、迭代历史 `hist`、停止标记及费用。历史列依次为目标、残差平方、正则、阻尼、接受指示、非零体元、状态残差与原始残差范数。触顶重放保存在 `continuations` 或专题的 `long`，主表仍用 48 次。同一件条件门控不另算作一次估计。缩写 `E` 在硬件设计指弱方向准则，在成像的后缀指原始扣空，`S` 指标准球软化，`G` 指依据原始训练 RMS 的门控。

## 4　实测计算开销

[分项账表](data/costs.csv) · [汇总程序](costs.py) · [并行重合记录](data/overlap.csv)。机器共享，表中墙秒按各项时钟求和，反映计算任务量，不能当作从开始到交付的经过时间。峰值按最大单进程 RSS 计，不代表并发总内存。主求解成本包括读取标称模型的准备时间。已有母研究数据的首次生成费用另见[母研究交接](../tap_tcm_hardware_codesign_flagship_20261213/HANDOFF_ZH.md)。

|范围|分项墙秒|有记录的 CPU 秒|峰值 MiB|
|---|---:|---:|---:|
|主设计、全态共同误差、各类新波、976 次拟合及 46 次延长|14,109.13|10,341.76|2,418.0|
|跨腔、连续调谐及证书复核|919.14|641.59|829.4|
|有限材料对与交叉读出|805.34|550.19|1,102.2|
|原码本公差、224 次拟合及 4 次延长|1,027.62|688.65|1,275.9|
|另计四个重合前向频点、一次装配、一次拟合和 B3 前期试算|216.42|157.60|已计入各项峰值|
|有记录项合计|17,077.65|12,379.79|2,418.0|

最后一项中部分日志只保留墙秒，评分 CPU、早期中断任务、编译、画图、重复核验和打包也未统一计时，合计仅为留存项。六个重合端点的产生是并发处理相遇，唯一保留的结果参与评分，重合计算不增加材料数。

主阵列粗筛 876 边、6³，主模型 1,968 边、8³ 反演，标定和名义真值 16³。投影分支另有细金属对照。两次完整组装对刚体复用的材料导数相对差小于 $9.44\times10^{-13}$。新缓存验证的主动带噪波复数最大绝对差小于 $5.46\times10^{-15}$，主表留出相对误差的最大重算差小于 $2.17\times10^{-13}$。这些是离散求解和实现一致性，不能据此声称连续场达到同样精度。

## 5　更正与已知限制

- 初次汇总将 D 与 E 的细层赢家覆盖为粗筛第一名。材料评分前修正为 G013 和 G024，保留[原始标签](data/errata/picks_before_label_fix.json)、[更正标签](data/picks.json)和 G031、M030 端点。程序曾出现行列式浮点警告，另用正定分解复算选码。病态最小奇异值读 `recheck.csv`，不从 Gram 矩阵的截断零判断。
- B2 发现本机一次 SciPy Cholesky 调用返回的非目标三角区有残留，直接当三角矩阵相乘会污染结果。旧五条和综合脚本分离保留，改用显式三角或 NumPy 分解验证 Gram，另一路遍历全部状态。B3 另以 SVD 路线计算。见[跨腔复核](bounds/data/audit.json)和[两点复核](pairs/data/check.json)。该故障结论只限定到此环境和路径。
- 公差每条带 3 个位置与 1 个倾角，加 12×3 支路 ESR 和相位，共 120 个量。没有对腔体整体尺寸、接缝、介质损耗模型、温漂或随机供电另建误差列。每件材料只配一个实际模拟误差方向，不能分离材料难度与装配难度。较大 RMS 也可能源于局部求解停滞。上述边界均保留在主结论。
