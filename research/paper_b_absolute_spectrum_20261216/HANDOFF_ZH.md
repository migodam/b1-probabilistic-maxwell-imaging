# Paper B　复算、审读与后续交接

[中文结果](REPORT_ZH.md) · [公式](THEORY_ZH.md) · [检验顺序](FREEZE_ZH.md) · [本轮下载](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-b-absolute-spectrum-20261216) · [上轮归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-b-observability-20261216)

## 1　最短复核路径

下载 [paper-b-absolute.zip](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-b-absolute-spectrum-20261216/paper-b-absolute.zip)，在空目录解压，保留 `research/` 和隐藏目录 `.artifacts/` 的相对位置。主包已包括前轮必要的模型、原时序、网格、算子、名义装配导数，本轮端口与材料矩阵、局部反应、机械微分、功率表、分离方向、投影矩阵与逐码代价。**复核主要结论只需主包。** 仅需重新渲染表格、图或网页时也不需要完整电场。

在解压根目录、可用 Python 3.13 和 C++17 编译器的环境执行

~~~bash
study=research/paper_b_absolute_spectrum_20261216
python3 -m venv .venv
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -r "$study/requirements.txt"
bash "$study/run.sh" verify
~~~

- `verify` 对保存的 20 个核心上界重新枚举全部码，改用尾矩阵 Gram 迹公式。对 S2 的核心方案改用 QR 消元。它从发布的码表整数逐位解码，以原始复阻抗复算 204 组回波，并复核 331 个全码分离证书。CSV 中开关码必须保留八个字符和前导零。
- `tables` 从保存的场阵列更新统计、证书核验、五项差分、图和网页，复用已完成的场求解、时序、谱和投影缓存。希望重新做时序搜索时可在新的解压副本、独立数据目录中执行下一项。
- `fresh` 在本轮数据目录的 `rebuilt/` 中重做原积分、动态场、局部检验、细体素、增强场、时序和上界，再输出表图。已完成的重算可以续跑。归档的上轮对照保持只读。不是同机时，建议先用冻结网格，Gmsh 版本及点序会影响重网格结果。大规模解使用稀疏分解，保持单线程数值库并按顺序执行。新算的 CSV 和图会写回当前解压副本的研究目录。

要从原始电场重放 408 个有限元方程和两个独立端口响应恒等式，另把 [2.70](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-b-absolute-spectrum-20261216/fields-2700.zip)、[3.00](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-b-absolute-spectrum-20261216/fields-3000.zip)、[3.15](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-b-absolute-spectrum-20261216/fields-3150.zip)、[3.50 GHz](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/paper-b-absolute-spectrum-20261216/fields-3500.zip) 四个文件解压至相同根目录。各含 102 个主分支和 12 个材料区增强分支的电场。详见[有限元复算说明](fem/REPLAY_ZH.md)。

~~~bash
sh "$study/fem/reproduce_fem.sh" check
sh "$study/fem/reproduce_fem.sh" one S2 A7 3500 sphere
~~~

本轮分别执行了数值求解、分项重放和全表复核。另从解压至独立目录的主包执行了核验入口。有限元另以不同消元路径直接复算两个指定工况并重放 408 个方程。材料区增强在 .025 档另外以两次直接分解核对共用分解，阻抗及导数最大相对差 $9.45\times 10^{-12}$ 以内。未将所有阶段再从零串行跑第二遍。

## 2　读表索引

同一频率的 S1、S2 和所有网格均配对。数据源为 Huijie Zheng 项目中 2026-12-13 的原腔体、待测布局和四频电路，经 2026-12-16 前轮冻结并只读复用。完整来源为 `research/paper_b_static_pltcm_tap/paper_b_pltcm_codesign.tex`、`research/paper_b_pltcm_robust_design_20261213/` 中的布局、时序及上界实现、`research/tap_tcm_hardware_codesign_flagship_20261213/` 中的积分场实现，以及 `research/paper_b_observability_p0p1_validation_20261216/` 中的锁定快照和边元。新目录不写回母稿和前轮求解器。只用公开的参考介质，未访问新盲测真值。完整编号位于 [observations.csv](data/observations.csv)，数据族为 `pb_absolute_20261216`，对应上轮 `pb_field_20261216`。

|目的|入口与约定|
|---|---|
|复核原时序的绝对谱|[metrics.csv](data/metrics.csv)、[spectra.csv](data/spectra.csv)、[effects.csv](data/effects.csv)。GHz=0 在表中表示原四频堆叠。相对量分母为 reference。S1 的零奇谱不作相对除法。|
|判断回波是否可达|[echo_domain.csv](data/echo_domain.csv) 的 all_margin 为全部状态的归一化功率包支持裕量，负值表示在包外。minimum_margin 对原 20 码扣除最低驻留。[intersection.csv](data/intersection.csv) 为两布局是否有共同目标。|
|重新分配时间|[schedule.csv](data/schedule.csv) 给出逐行实际命令。[echo_check.csv](data/echo_check.csv) 要求 complete=1 才能用作四频证据。[balance.csv](data/balance.csv) 同时保留失败方案。|
|复核共同支持|[common_codes.csv](data/common_codes.csv) 列替换的码，[transfer.csv](data/transfer.csv) 给各模型固定支持与替换后裕量，[common_power.csv](data/common_power.csv) 给实际两项功率和最长驻留。|
|核对全码上限|[bounds.csv](data/bounds.csv) 的编号是零基三进制码，最左端端口为最高位。[strict.csv](data/strict.csv) 给 S1 上限与 S2 实际秩，[achieved.csv](data/achieved.csv) 包括 S1 的时序实得值。used 指产生上界的公式，assembly 指比较目标。|
|定位残余误差|[channels.csv](data/channels.csv)、[mode_shift.csv](data/mode_shift.csv)、[wall_difference.csv](data/wall_difference.csv)、[radiation.csv](data/radiation.csv)、[微分复核](fem/shape_validation.csv)。|
|查看所有程序耗时|[主要场分解](data/costs.csv)、[单次成本](fem/timings.csv)、[局部反应和原始场](fem/CHECKS_ZH.md)、[积分设定](data/integral.csv)。共用同一次因子分解的工况不能重复累加。|

### 模型与时序命名

- **RWG** 为母稿原积分腔。**Match** 为同向片剖分的积分腔，S1 下半域镜射。**Mgap、Mpec、Mquad** 在此基础上各自换成带状源、理想墙或较高阶求积。**Wall** 系列仅改墙，**Strip** 系列仅改金属片。
- **L、C** 是上轮场和静电修正。**D、F、W** 分别为动态自反应、有限带宽源和理想墙。**A** 保持原交替片电流。**P6、P7** 对 A6、A7 增加区域内二次势，分别增加 1,428 个半域或 3,032 个全域自由度。场文件 `enhanced/` 中的 Q6、Q7 对应汇总标识 P6、P7。`em/Q6_*` 单独存储一次独立双分解校验，不重复用作主要结果。**V16、VM16** 为原、同向积分腔细体积算子。
- **history** 对应所有指定模型分别命中原目标。**within** 对应每个模型内两个布局相等，允许各模型的共同值不同。**anchor** 在此基础上固定首个模型的原目标。**common** 强制各模型和两布局都达到相同的新值。多模型联立时同一布局的开关码和时间完全相同。
- **Shared** 对应跨模型共享支持、分模型标定时间。名称中的前三个模型用来确定共同开关码，末尾是求解该表时间的模型。**Limit4** 为单次不超过 4 的补充试验。两者均命中原绝对目标。所有求解采用双精度。阈值、支撑及可达性解释详见[证明](THEORY_ZH.md)。

## 3　费用与研究边界

同机 Apple M4、24 GB，Python 3.13，四频独立任务可并行。下列为各任务经过时间之和，不代表总墙钟时间。主要场分解 112 组累计约 839 秒，另加按次准备时间和写出后按有限元表口径约 847 秒。局部反应 22 组约 107 秒，机械微分约 168 秒，12 个差商约 95 秒。积分法 56 个共享装配组约 338 秒。增强分解 16 组约 266 秒，进程峰值约 8.13 GiB。这些数字不包含全部复核、作图、打包或网络传输。上界文件中的时间为对应背景开始至该公式完成的累计时间。

可引用的结果是固定片空间与指定噪声下，两个原布局在多套离散内的严格分离，以及共同驻留不可行的分离方向。本轮未更新论文主稿。若继续做实物检验，优先冻结有限馈隙和端口参考面，逐频比较互阻和扣空复波，再决定是否可从离散证书外推。
