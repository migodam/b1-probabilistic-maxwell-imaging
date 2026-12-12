# P5 复现与数据

[研究报告](REPORT_ZH.md) · [交互切片](atlas.html) · [数据与封存预测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-physics-learning-20261212) · [代码目录](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/pm_ext_p5_physics_learning_20261212) · [手册](../experiment_handbook/index.html)

## 先核对输入

母文为 2026 年 12 月 9 日蓝图目录的 port_maxwell_report_v8.pdf，差分识别用 §2.5，开路与互易切线用式 (13)–(14)。[本文推导](METHODS_ZH.md)完整列出使用的方程，不依赖本机私有路径。必须在已有研究仓库根目录运行，以便加载同一套物理实现。

- [独立训练材料](generate.py) 种子 51212000–51212039。前 32 件训练，末 8 件只做诊断。生成器从高分辨率输入中只读公共设备 design.npz，不载入六件目标。每件一份上三角独立复热噪，奇偶序号分别使用 80、70 dB。逐层输入为本次物理轨迹，训练标签只从本目录的 training/ 读取。
- [成像与实测完整 ID](evidence/inputs.csv) 指向 pm_highres3d_20261211 与 fresnel3d_iop2009_pp13_tp5_20261208。[六件开域仿真来源](../port_maxwell_highres_3d_benchmark_20261211/handoff.html)提供 12³ 反演和 24³ 独立生成的工作包。选择 coded_70 和 coded_80。H1/H2、实际开关参数与材料都在另一目录。用于设备设计的空场和名义负载是公开输入。4.6 GHz 的几何与名义负载仅用于事后预测。频率、码、SNR、精修预算和前端均按同一物体配对。
- [闭腔 ID](cavity/inputs.csv) 复用 [high-Q 合成 PEC](../port_maxwell_highq_parasitic_20261209/index.html) 的六件旧材料及其独立造波，使用 p4_k20_s75_r2_l1。与开域主表分组。单独的 [三维实测来源](../port_maxwell_full_audit_remediation_20261211/fresnel.html) 由 Geffrin 与 Sabouroux 发布，TwoSpheres 为独立仪器标准。实测只用官方处理的版本，遵守原始数据使用范围。[原论文及数据入口](https://doi.org/10.1088/0266-5611/25/2/024001)。
- 既有材料、公开结果或对象外形在原项目已曝光。本次留出描述新求解代码能访问哪些复波。旧数据不计作新的独立总体。没有把已发表几何或成像目标给 A 训练，也没有在两批测试对象上选择超参数、轮数、最佳候选或去噪强度。所有解封后诊断均不改变终点。

## 从封存预测重算

将发布页的 pm-p5-physics-learning-20261212-replay.zip 在项目根目录解开，存档中以 .artifacts/ 开头。包内包含本轮三条数值链、训练标签和逐层参数、逐臂预测、实际收据、两套仿真父数据所需的输入及历史直接法体积。公开仓库目录内另有评分表及 [训练好的权重](evidence/weights.npz)。不分发实测原始 .exp 文件。实测评分需按下节取得原件。这里的代码示例以 Python 3.13 为例。包内有评分专用文件，交给推理程序时应沿用代码的路径白名单。

```sh
P=research/pm_ext_p5_physics_learning_20261212
D=.artifacts/pm_ext_p5_physics_learning_20261212
export PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -r "$P/requirements.txt"
unzip pm-p5-physics-learning-20261212-replay.zip
python "$P/evaluate.py"
python "$P/tables.py"
python "$P/audit_waves.py" sim
python "$P/verify_results.py" simulation cavity
python "$P/physics_checks.py"
python "$P/stability.py"
python "$P/cavity/evaluate_closed.py"
python "$P/cavity/plot_closed.py"
python "$P/cavity/tables.py"
python "$P/central_sphere.py"
python "$P/figures.py"
python "$P/atlas.py"
python "$P/accelerator/canonical.py" "$D/accelerator/canonical_sealed.npz"
python "$P/accelerator/score_fine.py"
python "$P/cloud_report.py"
python "$P/build_site.py"
```

[封存表](evidence/prediction_seal.json)列出全部文件及各终点实际记录。[evaluate.py](evaluate.py)先核对完整清单再读 vault，调用母研究的 material_metrics 与 wave_metrics。全部新轨迹保留完整精度的 12³ 材料、H1、H2、四频成像波预测和逐层材料。H1 用 4×24×2×4 全部复数，H2 只取 24×4×4 的互易上三角。[独立复算](verify_results.py)另以数组直接求和，比较投影、材料、IoU、拟合波、留出和精修下降。网页切片以 1/4096 为显示精度，分割位由原数组生成。表和论文图的度量从未量化数组计算。交互图中的逐码曲线按各组复热噪声 RMS 归一后保留六位小数。

## 重新训练和反演

使用独立工作副本，以免覆盖既有研究文件。另指定空的 P5_STORE 以避免旧文件被当作断点续跑。本次正式运行的 NumPy、SciPy、Torch 版本和平台详见[训练账本](evidence/training.json)。脚本为 CPU 单线程子任务。若改变并发数，墙钟和限时接纳数可变。scikit-rf 仅用于复核母电路，可选。

```sh
export P5_STORE="$PWD/.artifacts/pm_ext_p5_physics_learning_20261212_rerun"
mkdir -p "$P5_STORE"
python "$P/generate.py" --workers 3
python "$P/train.py" --workers 3
python "$P/rf.py" --out "$P5_STORE/rf"
python "$P/physics_checks.py"
python "$P/stability.py"
python "$P/infer.py" --workers 3
python "$P/evaluate.py"
python "$P/tables.py"
python "$P/audit_waves.py" sim
python "$P/verify_results.py" simulation
```

只做迁移时可直接使用发布的权重和训练账本，不运行 generate、train、physics_checks、stability。物理检查和数值稳定性分析需要独立诊断数据。RF 各块从上游输出估图表，真馈线参数只用于造波。实测与闭腔各用自己的原始算子。严格位级复现会受到浮点运算与有限内迭代影响，跨机请使用发布的预测来核对本文数字。子问题的内迭代触限不代表外层数值收敛。

## 实物、闭腔与历史对照

- [Fresnel 复现规程](fresnel/REPRODUCE_ZH.md)给出从 IOP 的 .exp 分包、唯一的 TwoSpheres 标定、四份限时求解、读出与评分。以原母路径恢复后可运行下列命令。限时截止只适用于接纳，读出和独立核验另计。相同材料阈值按各自母研究确定，实测 .5、闭腔 .35、开域 .30。
- [闭腔操作](cavity/METHODS_ZH.md)使用 P5_CAVITY_OUTPUT 指定新目录。先材料、再裸阵、再新频码和两个留出预测、最后评分。各装置通过实部材料上的同一去噪公式连接。闭腔噪声合同、阵列、盒和边界由相应母研究给定。
- 直接法和无源 Fisher 的开域历史端点取自同一存档的 highres_3d_scores.csv，按预算、对象和 SNR 对齐。[原始母表](../port_maxwell_highres_3d_benchmark_20261211/evidence/highres_3d_scores.csv)同时保留更长日程及估计网络的开销。历史时钟用 charged_seconds，只用于描述性对照。主结论的学习增量用当轮 C。

```sh
unset P5_STORE
python "$P/fresnel/score.py"
python "$P/fresnel/verify.py"
python "$P/fresnel/diagnostics.py"
python "$P/verify_results.py" real
python "$P/audit_waves.py" real
```

## 可继续检验的问题

旧结果限制了结论范围。需要单独检验训练频带的采集失配与空间离散，应先补独立训练族的跨网格造波，并保留同一 12³ 投影标签、码与噪声，固定网络重新评分。若要区分步数与先验，需要在新材料上同时冻结同一物理工作量和同机接纳时间。若要验证仪器部署，需要实际重接、标准件读出和独立目标新频率。这里的理想参考面数值重放不能回答真实电缆的重复标定精度。

## 把高负载复算放到 Colab

[打开 Colab 笔记本](https://colab.research.google.com/github/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/pm_ext_p5_physics_learning_20261212/accelerator/P5.ipynb) · [查看笔记本源码](accelerator/P5.ipynb) · [输入白名单](accelerator/bundle.py) · [细网格设计](accelerator/FREEZE_ZH.md)

[云端结果与分项计时](CLOUD_ZH.md)。四个模式按任务各自下载小包，不需要把项目盘或 Google Drive 挂到运行时。CPU 分支可以在没有 GPU 的 Colab 会话独立运行。选择与本次主表相同反演时，用 cpu 模式。

- [CPU 输入包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p5-physics-learning-20261212/pm-p5-online-cpu.zip)只含 70/80 dB 的 coded、对应噪声标度、公共几何、代码、训练记录和权重。重算 84 条轨迹，产出 cpu_predictions.zip。在单独的项目副本中先恢复母数据，解开新预测使其配套替换预测目录、批次计时与封存清单。然后依次执行 evaluate.py、tables.py、verify_results.py simulation。不要把不同机器、不同运行的臂拼成一份配对时钟。网页表内的限速说明特指本次正式批次。
- closure 模式用云端 CPU 比较理想与去嵌两面在相同数字精度下的展开轨迹及 H1、H2 预测。输出 canonical_sealed.npz。用 [canonical.py](accelerator/canonical.py) 汇总两面逐项差值，完全不使用标签。
- [70 dB 输入包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p5-physics-learning-20261212/pm-p5-online-cuda.zip)与 [80 dB 输入包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p5-physics-learning-20261212/pm-p5-online-cuda80.zip)各含当档 18 个固定材料、名义负载和正演代码。选择 cuda 或 cuda80 模式在 T4 或 L4 上执行 [fine.py](accelerator/fine.py)。把同一 12³ 材料逐格复制到 24³ 后求解 18 个右端，含 2 个探头模式。CUDA 单精度复 FFT 与 BiCGSTAB 求场，在云端 CPU 以复双精度复查相同离散核的全域原方程，必要时用母求解器重解失败右端。每频原方程误差、回退、峰值显存和墙钟保存在 fine_sealed.npz 和 fine80_sealed.npz。两个文件分别对应 70 和 80 dB。

在已恢复本文主预测和评分的独立副本中，将三个云端封存文件放在 D 对应的 accelerator 目录。用前述三个汇总脚本重算结果。实际计算使用同一批白名单文件与 Python 入口。Colab CPU 做数字闭合，T4 与 L4 做两档细格读出。主批次的 84 条轨迹由本机生成。cpu 模式是完整移植入口，未在云端重复计时。笔记本用于启动已发布的脚本，执行时请留意云端计算资源消耗。用 [bundle.py](accelerator/bundle.py) 从本轮 84 条原始预测重新打包。

所有复算包明确区分用途。回放和评分包含离线标签，在线推理只使用分离的白名单分包。网页上的交互曲线在复波预测与对象封存后才生成。实测波只显示分箱汇总，复算分量分布需恢复原始数据。
