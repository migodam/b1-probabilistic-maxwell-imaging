# P3 复算与研究交接

[研究报告](REPORT_ZH.md)　[几何证明](THEORY_ZH.md)　[交互切片](atlas.html)　[代码目录](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/pm_ext_p3_manifold_riemannian_20261212)　[复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p3-manifold-20261212)

## 研究边界

本轮以 Zheng Huijie 的 `research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf` 为母文，检验固定复辛乘子下的原波校准、严格无源散射网络的内蕴优化、跨频符号检验及图表与材料的联合稳定性。保留[开工主张](CLAIMS_ZH.md)、[三维合同和判据冻结](FREEZE_ZH.md)、[校准合同](calibration/FREEZE_ZH.md)和[两块材料实验的追加决定](JOINT_FREEZE_ZH.md)。原论文仅作研究输入，不是脚本依赖。

70 dB 六件和 80 dB 空心立方体的两档材料、所有第一阶段消融、主动校准和两块材料的三档求解均已完成。数据由原项目团队及本轮数值实验生成。原先已知空心体失败，试算过同批训练波的几种判据。这里是回顾性干预。没有在评分真值上调参，也没有新的盲样本或实物数据。父批曝光不因本轮另行封存而消失。

## 从保存数组直接评分

将 `pm-p3-manifold-20261212-replay.zip` 解到独立目录，保留 `research/` 与隐藏目录 `.artifacts/` 的相对位置。在该目录执行下面的命令。评分会在本副本内重新写入 CSV，加 `--figures` 会重画 PDF、SVG 和图册。脚本不需要访问网络。实验使用 macOS Apple M4、Python 3.13.13、复双精度、每进程 BLAS 单线程。其他平台可能在病态平方根、近并列解、停止轮数和计时上有所不同。

```sh
p=research/pm_ext_p3_manifold_riemannian_20261212
python -m pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.1 mpmath==1.3.0
python -B "$p/replay.py" --figures
```

本次从独立目录中去掉报告内所有预计算 CSV 和图，只用程序、模板、输入、端点和运行记录，已完成上述评分和重绘。应看到高频 72 次判别有 72 张唯一证书，70 dB 三法长预算 L2 中位约为 0.32203、0.32202、0.32100，80 dB 原拟合只换支为 0.38385。校准主表共 18,156 行，另有 30 个长预算端点。四口断图时可能出现 SciPy 主平方根病态警告。`replay_rf.py` 的独立读出会列出其中 76 个病态散射读出，合并根残差标记后共 99 项不可进行材料排名。不要丢弃这些行。

原文、HTML、14 组 PDF/SVG 及 `atlas.html` 已在包中。若编辑 Markdown 后需要重建正文页，另装 `Markdown==3.11.4` 并执行 `python -B "$p/render.py"`。页面公式由 MathJax 显示，离线可直接读 Markdown 或本地图册。

## 文件与读权限

以下相对路径是[打包程序](package.py)使用的布局。`h` 与 `o` 分别表示母批和本轮结果目录。

```sh
p=research/pm_ext_p3_manifold_riemannian_20261212
h=.artifacts/port_maxwell_highres_3d_benchmark_20261211
o=.artifacts/pm_ext_p3_manifold_riemannian_20261212
```

|位置|内容和用途|
|---|---|
|`$h/legal`、`network_cv`、`network_selection.json`|母批原训练波、码本、每码外推的真实评分及外折选择。对当前件只聚合另外五件。|
|`$h/stage1`、`predictions`、`sealed_predictions.json`|原严格无源两阶段的网络和完整 Fisher，原两阶段及一步法封存预测。只取 P3 需要的方法，未复制母批其他臂。|
|`$o/network`、`controls`|Bergman 加 Möbius 及欧氏加法、欧氏 Möbius、Bergman 加法三种网络对照。均用名义负载。|
|`$o/pilot`、`pilot_siegel`、`choice`、`certificates`|低两频重建、高两频预测、全部 4096 个候选的三种评分及图和特征值。`change_2` 与 `change_3` 按 3.6 和 4.2 GHz 排列。|
|`$o/cayley_cross`、`siegel_cross`|各自的换支网络、两档材料、H1/H2、迭代轨迹和延期记录。原 Cayley 若不变号则复用原预测，不重复求解。|
|`$o/imaging_seal.json`、`$h/vault`|首先核验训练波、权重、材料盒和物理残差并封存。随后才读细真值、真实负载和留出测量。|
|`$o/calibration/inputs`、`predictions`|107 组基础输入及分离的 `*_truth.npz`，压力测试由保存噪声向量生成。预测、计时、直接有限图表重放及长档。详见[校准交接](calibration/CALIBRATION_ZH.md)。|
|`$o/joint`|独立双块实验。`legal` 给出训练阵列和标准，`vault` 用于离线计分。`predictions`、`long`、`schur` 按预算分开保存。|
|`research/port_maxwell_highres_3d_benchmark_20261211` 及两个依赖目录|原材料求解、独立评分、VIE、`kernel3.py`、开关设计及加载映射，按原相对位置随包提供。|

完整观测 ID 可查[实验手册](../experiment_handbook/)和[校准逐条件索引](calibration/OBSERVATIONS.csv)。三维父 ID 例如 `pm_highres3d_20261211_hollow_cube_80_coded`、`pm_highres3d_20261211_hollow_cube_80_h1`、`pm_highres3d_20261211_hollow_cube_80_h2`。派生预测 `pm3_sign_hollow_cube_80` 与前者配对。双块跨网格示例为 `pm3_J0_n12_d1_train` 和 `pm3_J0_n12_d1_held`。登记的三族为 `pm_p3_sign_20261212`、`pm_p3_joint_20261212`、`pm_p3_rf_20261212`。

上游四口与阵列波来自原审计 [c_broadband_rf.py](../port_maxwell_full_audit_remediation_20261211/c_broadband_rf.py) 所在研究的同相位和有限开关结果。0.5–4 GHz 分布线板来自 [hardware_bench](../port_maxwell_hardware_bench_20261209/simulate.py)。随包直接给出各条件输入。只有从母项目的电路、Touchstone 及历史证据重新制备输入或重做历史表摘录时，才需要完整母树和额外电路依赖。母批 16³/32³ GPU 实验没有进入 P3。

## 重跑本轮求解

在新解压副本操作。复用原观测、已封存的两种基线和原外折选择。不要混用不同版本的缓存文件。路径可用 `P3_INPUT`、`P3_OUTPUT`、`P3_RF_STORE` 变更。三维任务会创建指向原 `legal` 的目录符号链接，机器需支持符号链接。`P3_TABLES` 可单独改变成像 CSV 的目录，整套复算时保持默认。

```sh
set -e
p=research/pm_ext_p3_manifold_riemannian_20261212
o=.artifacts/pm_ext_p3_manifold_riemannian_20261212
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export P3_OUTPUT="$PWD/$o-again"
mkdir -p "$P3_OUTPUT"
python -B "$p/pilot.py"
python -B "$p/run_imaging.py" cayley --workers 2
python -B "$p/run_imaging.py" siegel --workers 4 --cases 0 2 6 3 4 1 5
python -B "$p/mechanism.py"
python -B "$p/seal_imaging.py"
python -B "$p/score_imaging.py"
```

`--cases 0` 只运行 80 dB 空心立方体。`1…6` 依次为四立方体、偏心核壳、空心立方体、双立方体、交叉棒、渐变壳的 70 dB 主组。单独跑一个案例不满足全批封存条件。较小内存可把进程数降至 1。两阶段网络权重与材料坐标的同步变换在 [run_imaging.py](run_imaging.py)。`mechanism.py` 还计算其余网络诊断。首批试算图的下三角曾含全波数值求解造成的微小非对称量，正式判别证书在 `certificates/` 中逐一以上三角镜像重建，逐候选检验与亲和度目标相差小于 $10^{-11}$。这一修正未改变选支。`choice/` 用于读取实际评分和选择，谱隙以 [signs.csv](evidence/signs.csv) 为准。

```sh
python -B "$p/joint.py" acquire
for mode in short long schur
do
  P3_JOINT="$mode" python -B "$p/joint.py" run
  P3_JOINT="$mode" python -B "$p/joint.py" evaluate
done

export P3_RF_STORE="$P3_OUTPUT/calibration"
mkdir -p "$P3_RF_STORE"
cp -R "$o/calibration/inputs" "$P3_RF_STORE/"
python -B "$p/calibration/solve_rf.py"
python -B "$p/calibration/finite_chart.py"
python -B "$p/calibration/long_array.py"
python -B "$p/replay.py" --figures
```

[校准明细](calibration/results.csv) 中的 `status=ok` 只表示程序输出有限值。判断四口绝对 S 时，同时查阅[无效材料读出清单](calibration/invalid_readouts.csv)、[高精度读出](evidence/rf_unstable.csv)和未经校正的两列。原程序计时和直接重放计时分列。[材料评分](evidence/imaging.csv)中的 `source=archive` 表示父批同一 M4 的计时，[三维汇总](evidence/summary.csv)含共享选参分摊前后两列。并发条件不恒定，应结合格林算子右端次数和停止原因解释耗时。

## 继续研究的起点

最值得检验的失败模式是低频本身定向错误，或网格偏差沿候选分界面的法向累积。下一轮可使用未曝光材料，预先锁定判据、拒判门槛及额外定向负载。比较带跨分量桥的测量和同采时的对角测量，检验能否在缺少可信低频锚时给出物理保证。材料端同时保留原始波外推与连续误差，避免联合校准吸收材料响应后只按留出排序。本轮没有在运行的后续作业。
