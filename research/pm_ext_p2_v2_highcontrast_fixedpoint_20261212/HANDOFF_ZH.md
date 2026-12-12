# P2-v2 交接与复现

## 续验与本次完整复算包

[续验版本](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-resonant-20261212) 中的 pm-p2-v2-resonant-20261212-replay.zip 包含本页后续所述早期包的复算输入，以及新结果。请保留解包后的隐藏目录。脚本从解包根目录运行，实测只公开派生数值、材料、图和代码。实测原波须另备同版授权数据。三条线的输入、冻结文件、设备、时间口径、逐条命令与失败记录在以下交接页。

|子问题|主要证据|复算入口|
|---|---|---|
|114 模闭腔与全可见亮块定理|[独立几何、阶段互换和尖锐反例](resonance/REPORT_ZH.md) · [观测登记](resonance/observations.csv) · [自由切片](resonance/viewer.html)|[CPU 复算与图表](resonance/HANDOFF_ZH.md)|
|三维开放域|[独立 22³ 与两套测量网](synthetic2/REPORT_ZH.md)|[L4 交接](synthetic2/HANDOFF_ZH.md) · [重算命令](synthetic2/REPRODUCE_ZH.md)|
|Institut Fresnel 3D|[真实两件与阶段误差](fresnel2/REPORT_ZH.md)|[正式求解、读出与独立检查](fresnel2/HANDOFF_ZH.md) · [保边探索](fresnel2/edge/HANDOFF_ZH.md)|

## 初版复现索引

[中文报告](REPORT_ZH.md) · [定理、推导与反例](THEORY_ZH.md) · [交互相图](explorer.html) · [三维图册](atlas.html) · [版本和复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-highcontrast-20261212)

## 怎样使用归档

先读[实验手册](../experiment_handbook/README.md)和[本轮物理命题](TASK_ZH.md)。历史依据是[母论文 V8](../port_maxwell_v6_blueprint_20261209/RESEARCH_REPORT_V8_ZH.md)、[首轮报告](../pm_ext_p2_fixedpoint_spectral_20261212/REPORT_ZH.md)及其[理论](../pm_ext_p2_fixedpoint_spectral_20261212/THEORY_ZH.md)。本地原始提问留在私有实验目录的 ORIGINAL_INPUT.md。

使用 Release 中的 `pm-p2-v2-highcontrast-20261212-replay.zip`。解至独立目录，保留同级的 `research/` 和隐藏目录 `.artifacts/`。前者保存脚本、报告、图和较小的派生数据，后者保存合成观测、封存端点、失败轨迹和离线真值。代码仓库的自动源码压缩包缺少后者。成员范围见 [release_bundle.py](release_bundle.py) 和 [合成清单](synthetic/release_whitelist.json)。不公开受限实测波形、原始测量归档、会话或机器凭据。

以下从解包根目录执行。复算用副本保存新输出，保留原有计时和封存结果。记录环境见 [requirements.txt](requirements.txt)。计算量大的步骤使用任务专属 Colab 运行时，三维开域和波迭代用 L4，实测用 T4，细格采集和闭腔用云端 CPU。两件 216 参数的早期开发和离线表格复核使用本地单线程。设备间的时间不直接比较。

~~~sh
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
D="research/$P"
A=".artifacts/$P"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$D/check_results.py"
python "$D/cavity/no_load.py"
python "$D/fresnel/public_checks.py"
~~~

前两条 Python 命令只需 NumPy 和标准库。第一条核对前向双残差、1,080 组闭腔谱、378 个受时限约束的原波选点、936 条联合通过判定，另查 144 个 12³ 新旧组配对估计和 567 个观测 ID，从电路重算 36 个随机材料端点，并从数组重算开放体 72 个主端点和实测 26 份标称材料。第二条用存档矩的二进制有理数精确检验 36 组不等式。第三条只核对公开实测派生结果。原始留出波评分须有同版实测档案。

## 各组的观测、算法和重算顺序

|问题|主要输入与可见性|重算入口|
|---|---|---|
|固定材料的内层步数|P2 首轮两个已公开开发体的 12³ 投影。真材支撑只用于前向|[L4 命令和计费](wave/REPORT_ZH.md) · [初始约定](wave/FREEZE_ZH.md)|
|开放体采集|54 个完整 ID，四频训练加隐藏端口和带外频率。24³ 与 32³ 各自求解|[生成、恢复和交叉核查](acquisition/README.md) · [观测表](acquisition/observations.csv)|
|开放体材料|训练仅见 legal。正式 72 条路径和另 27 条 16³ 拟合。历史 9 档两件已曝光|[正式约定](synthetic/FORMAL_FREEZE_ZH.md) · [命令](synthetic/REPRODUCE_ZH.md) · [交接](synthetic/HANDOFF_ZH.md)|
|模态闭腔|513 个完整 ID。各包的 legal 只供拟合，vault 和 offline 只供评分。Q=500|[观测表](cavity/observations.csv) · [主合同](cavity/FORMAL_ZH.md) · [首组迁移](cavity/TRANSFER_ZH.md) · [细格确认](cavity/REPLICATION_ZH.md)|
|两件 Fresnel 实物|沿用 IOP 处理版 13 个 PP 训练频点。只将校准、合法 PP 波和预测键送入私有 T4。留出标签保留在离线端|[开发记录](fresnel/DESIGN_ZH.md) · [评分和 T4 重放](fresnel/HANDOFF_ZH.md)|

54 与 513 都是含网格、噪声和角色区分的观测版本数。统计单位是独立材料或实物。同一目标的网格、频率、时限和算法不能扩充样本数。首轮和历史实测的曝光记录保留。新开放体七个条件只属三个几何族。另行生成的两组各 18 件随机材料只检验规定模态腔中的迁移。

### 用保存的结果重建图和表

先安装数值与绘图依赖。以下不触发大规模拟合。若希望重做 GPU 数值，先按各分报告在独立副本恢复输入和运行程序，保留原始版本。波迭代的新 CSV 放在副本的 `$D/results/`。开放体离线评分器还需 PyTorch，CPU 版即可。

~~~sh
python "$D/wave/phase.py"
python "$D/wave/subspace.py"
python "$D/wave/results.py"
python "$D/plots.py"
python "$D/cavity/analyze.py"
python "$D/cavity/spectra.py"
python "$D/cavity/resolution.py"
python "$D/cavity/replication_score.py"
python "$D/cavity/replication_figure.py"
python "$D/cavity/figures.py"
python "$D/fresnel/figures.py"
python "$D/explorer.py"
python "$D/atlas.py"
python "$D/render.py"
~~~

[前向记录](results/forward.csv)保留首次记录过门的检查间隔。交互相图重算 55 组 Q 与对比度、每组 4 种参考的全部 49 个矩阵幂范数，核对峰值与第 48 步。图册从保存的材料和评分表读取，比较时固定色标，参考格和阈值随实验合同而异。开放体原图的三维等值面、体积和误差复算见[分项命令](synthetic/REPRODUCE_ZH.md)。

### 从零运行闭腔试验

使用只含源码和 `cavity/codebook.npz` 的独立工程副本，保持相对目录。不要在归档树原地重新生成观测。按顺序共用一个云端 CPU 输出根。优先检查每次终端返回值，中断后已有端点按该脚本的恢复规则处理。

~~~sh
set -e
for code in replay coded_replay order_replay cover_replay refine_replay transfer_replay depth_replay large_replay pole_replay replication_replay
do
  python "$D/cavity/$code.py"
done
python "$D/cavity/analyze.py"
python "$D/cavity/spectra.py"
python "$D/cavity/resolution.py"
python "$D/cavity/replication_score.py"
python "$D/cavity/replication_figure.py"
python "$D/cavity/no_load.py" --build
python "$D/cavity/figures.py"
~~~

1. `replay.py` 先核对导数及模态 CIE，生成 24³、32³ 和改截断的 32³ 数据，只从有噪训练包拟合。封存 72 个终点再评分。用 [analyze.py](cavity/analyze.py) 核查复阻抗和探针电压。精确界以本轮 24³ 存档矩为准。重新生成时 `--build` 使用新矩，需重验全部不等式。
2. [逐码](cavity/CODED_ZH.md)使用开放体 3 GHz 的 24 个名义码和负载。 [端口覆盖](cavity/COVER_ZH.md)及[随机几何](cavity/TRANSFER_ZH.md)另需能切换主动端口并统一寄生负载的装置。不能把后者的性能当作固定四口硬件的改进。
3. [追加确认](cavity/REPLICATION_ZH.md)先复用旧的 18 个合法训练包，再生成 18 件不同的随机材料。原采集合同保持不变。将 144 条 12³ 路径全部封存后使用 `replication_score.py` 独立读出。在专用 Colab 中，可用 `pack_replication.py` 生成只带旧组训练波的入口，归还的 `pec_replication.zip` 解至 `$A/cavity/replication/` 后在完整工程副本中评分。
4. [模态数](cavity/ORDER_ZH.md)、[材料细化](cavity/REFINE_ZH.md)、[70 与 114 模](cavity/DEPTH_ZH.md)、[12³ 独立拟合](cavity/LARGE_ZH.md)和[极点分析](cavity/POLES_ZH.md)属于已曝光的追加诊断。114 模先做敏感性，随后单独约定为独立 32³ 训练输入。末次极点分析不再调整材料。
5. 两件早期开发在 `$A/cavity/tiny` 和 `early`。先生成 24³，再按下列命令单独重放。[开发设想](cavity/DEV_ZH.md)中提及二次先验从 0.01 退回 0.002。实际 `dev.py` 的 early 六段均为 0.01，以运行代码为准。正式算法单列。

~~~sh
python "$D/cavity/fit.py" --dest "$A/cavity/tiny" --steps 10 --methods DBIM Port
python "$D/cavity/score.py" tiny 24
python "$D/cavity/dev.py"
python "$D/cavity/score.py" early 24
~~~

## 不能丢掉的反例

- Anderson(24) 减少块步数。相同问题的无预条件块 GCR 更省时。记忆 6 的未过门记录和直接解费用都保留。
- 第一组随机闭腔材料按预定 6³ 投影通过 14 件，软状态也通过 14 件。第二组另以未投影 24³ 材料为主终点。真实空间误差、低秩不可辨识和提高截断后 H2 恶化限制了结论。
- 开放体开发首版的复权右乘漏转置，错误版本、修正及实增广验证见[分报告](synthetic/REPORT_ZH.md)。同先验的四项同时改善为 0/7。不能将形态先验的收益记到端口名下。
- 实测两件只检验本轮在线未见的留出行。48³ 是固定 24³ 候选的独立重读。标称几何和实物真材须区分。详见[实测结果](fresnel/REPORT_ZH.md)。

建议下一次优先检验两项互相独立的假设。在可切换的实际多端口装置中，以同码噪声和同一软状态基线测试双侧耗散的增益。在更高阶的闭腔中先量化端点频率漂移与线宽的比值，再设计训练频带和材料离散。此前经过多轮诊断的三件高阶目标不宜继续用作独立成功证据。
