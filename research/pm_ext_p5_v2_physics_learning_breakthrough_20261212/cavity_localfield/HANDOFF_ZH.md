# 局域场先验闭腔试验复算说明

[主报告](REPORT_ZH.md) · [逐件结果](TABLES_ZH.md) · [物理推导](THEORY_ZH.md) · [事前规则](FREEZE_ZH.md) · [观测 ID](observations.csv) · [发布明细](PACKAGE_FILES.csv) · [外部依赖](EXTERNAL_INPUTS.csv)

## 1　输入及冻结

从 [Inv_SLAM 研究仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 根目录执行，遵循[实验手册](../../experiment_handbook/README.md)、[算子与设备](../../experiment_handbook/OPERATORS_ZH.md)和[基线勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)。复算需 Python、NumPy、SciPy、PyTorch CPU、threadpoolctl，作图另需 Matplotlib 和 DejaVu Sans。代码使用既有共享算子的相对路径，无云服务依赖。

- [高 Q 母观测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 的 closed_modal 下 contract.json 和 legal.npz。原组 pmpc09_3d_01 至 06 仅取 p4_k20_s75_r2_l1 与名义装置。sealed.npz 只在裸阵封存后提取 H2 名义码，完整复波封存后评分。
- 新族 pm_p5_v2_closed_localfield_confirmation_20261213 共 p5lf_3d_01 至 06。每件三份完整 ID，分别取 3 GHz 入带、3 GHz 新站和 3.36 GHz 新码。[observations.csv](observations.csv) 中每个对象的数组键和编号一一对应。代码使用旧程序材料生成器的新种子 14583200 至 14583205。计分后这些材料已曝光，不应再作首轮确认。
- 可选的[前轮未白化结果](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-overlapping-20261212)只在成绩封存后复核 R 组 C0 和 N 是否与此前 C0 和 F 一致。解算端不需要该文件。

单机示例把需要隔离的评分参考移到计算进程不读取的子目录。实做时先把参考传回离线侧并从求解机移除，隔离更严格。物理求解器只收公开合同、合法入带波和名义器件。要按相同权限边界复算，可用独立的采集、求解及离线主机。每个进程的输入见下文。

## 2　从生成或已存观测重放

在 bash 中使用新的输出目录。原始封存文件和冻结记录保持不变。下例按同一合同重新生成确认组。若要复用存档测量，把调用 confirm.py 的一行换成复制本轮 confirmation 子目录。停止原因和计时可随处理器及浮点实现改变。前次预测的跨设备末位差仅作核验，不作为复演的选型依据。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
D=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
X="$U/cavity_localfield_replay"
Y="$J/cavity_localfield_replay"
test ! -e "$X"
test ! -e "$Y"
mkdir -p "$X" "$Y/inputs" "$Y/scored"
cp "$U/cavity_localfield/"*.py "$X/"
cp "$U/cavity_localfield/"{CLAIM_ZH.md,FREEZE_ZH.md,LOCK.json,observations.csv} "$X/"
export PM_LF_OUT="$Y"
export P5_CAVITY_INPUT="$Y/inputs"
export PM_LF_HISTORY="$J/cavity_response"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
cp "$D/contract.json" "$Y/inputs/"
python "$X/freeze.py"
python "$X/confirm.py"
mv "$Y/confirmation/sealed.npz" "$Y/scored/confirmation.npz"
cp "$D/legal.npz" "$Y/inputs/"
python "$X/online.py"
mv "$Y/scored/confirmation.npz" "$Y/confirmation/sealed.npz"
P5_CAVITY_INPUT="$D" python "$X/nominal.py"
mv "$Y/confirmation/sealed.npz" "$Y/scored/confirmation.npz"
python "$X/forecast.py"
python "$X/double.py"
mv "$Y/scored/confirmation.npz" "$Y/confirmation/sealed.npz"
export P5_CAVITY_INPUT="$D"
for step in grade verify provenance history attribution mechanism paths tables figures
do
    python "$X/$step.py"
done
~~~

若无需对照历史数组，可以去掉循环中的 history。原记录的 double.py 和离线评分均在留出预测全部封存后执行，二者互不需要对方的输出，后续的误差分解和权重复核需要两份结果都就绪。

## 3　从已存数组独立复核

下面只重算分数、试探受理、误差分解、坐标变换、连续场采样和图表。不调用新的三维体解。另可在同一份副本中先执行 double.py，重做 48 个终态的复双精度体解。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
X="$U/cavity_localfield_review"
Y="$J/cavity_localfield_review"
test ! -e "$X"
test ! -e "$Y"
cp -R "$U/cavity_localfield" "$X"
cp -R "$J/cavity_localfield" "$Y"
export PM_LF_OUT="$Y"
export P5_CAVITY_INPUT=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
for step in freeze grade verify provenance history attribution mechanism paths tables figures
do
    python "$X/$step.py"
done
~~~

## 4　原始证据与日志

[manifest.txt](manifest.txt) 列出相对本轮 .artifacts 子目录的数值文件。[PACKAGE_FILES.csv](PACKAGE_FILES.csv) 采用仓库根目录相对路径，含 65 项脚本、表格、图件与文档，71 项数值证据。24 项共享程序、母观测与可选历史文件另列为 [EXTERNAL_INPUTS.csv](EXTERNAL_INPUTS.csv)。在原工作树执行 `python research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_localfield/manifest.py` 可重建清单并核验时序、预算、表行、数组与脚本。图表重放副本中的新时间戳与归档日志不属于原始执行记录。

- confirmation/legal.npz 为六件新组的码表、名义反射与带噪入带波，confirmation/sealed.npz 为离线参照。confirmation/acquisition.json 记录生成时序。
- 每件每臂的单独 NPZ 保存原始开路波、材料起点与终点、所有试探及上三角带载波、投影前后引导与 trace_json。L、N、B 含输入坐标、样本、原始和链式曲率。N、B 还保存 3745 个网络参数和拟合尺度。所有文件均可用 NumPy 的 allow_pickle=False 读取。
- materials.npz 为汇总两格材料和入带预测。bare.npz 为 14×14 与 12×12 裸阵。nominal.npz 只含 12 份 8×8 名义码。predictions.npz 为同一终态两格材料及 H1 的 2×4、H2 的 8×4×4 复波。对象轴先 R 再 T，方法轴 C0、N、L、B。对应封存回执为 materials.json、bare.json 和 seal.json。
- double.npz 保存独立复算的原波、两个留出波、H2 首码增广解和两个坐标的曲率。tangent.npz 保存以 C0 为共同点的均值、块内响应及精确非线性余项。两者均为事后核验，不进入在线选择。

## 5　执行记录

同一专属单线程 x86_64 Colab CPU，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cpu，无 GPU。2026 年 12 月 13 日新加坡时间，00 时 16 分 23 秒冻结。首次远端命令因工作目录重置，在打开采集日志时终止，未进入生成器。补建本次输出目录后原生成程序完整执行一次，耗时 48.110 秒。00 时 18 分 08 秒六件完成，封存参考回传并从求解机移除后，再交付原组六件合法输入。

00 时 23 分 17 秒材料封存，45 秒全部裸阵封存，之后提取名义 H2 码，55 秒全部预测封存。00 时 24 分 00 秒评分。整批拟合含装配 285.079 秒，裸阵 27.483 秒，名义码与带载响应 0.037 秒。每端点计费时都全额扣除冷装配 46.398 秒，内含入带 18.427 秒、留出 27.972 秒。实际整批只装配一次，摊销列独立保留。进程启动、软件导入、观测生成、文件传输、证据封装和离线评分不计入反演。独立复双精度重算另用 98.650 秒，所有证据回传后于 00 时 25 分 52 秒释放本次专属实例。

主终点冻结后另作描述性受理步数核查，paths.py 从原试探读取共同步数和各自终点材料。该步骤无新求解、无中间留出读出。复查保留正式得分，不改变任一停止位置。

在仅含清单内代码、冻结文件、原始数组、独立体解精度记录及外部依赖的副本上重做了离线核验。首次最简副本省去 precision.json，误差分解按缺失项停机。补齐已归档的精度记录后，scores.csv、deltas.csv、signed.csv、paired_effects.csv、mechanism.csv、coordinate.csv、path_materials.csv、matched_steps.csv 和 TABLES_ZH.md 均与原文件逐字节一致。独立体解耗时和精度统计由 double.py 生成，免体解复查时须一并保留这份记录。
