# E2　几何消融与盲成像排程核对

**正文宜写“各布局沿用同一套预先冻结的 `locked_plan`”。** 表 I 和历史盲成像从同一个归档 `paper_b_observability_p0p1_validation_20261216/locked/designs.json` 取各布局的 `plan`。S1 和 S2 在 2.70、3.00、3.15、3.50 GHz 的 20 个码中分别只有 2、2、0、0 个共同码，连同驻留权重比较时四频的交集均为空。几何消融另外控制了激励，七行均原样使用 S2 的 80 条命令及驻留。这样可分别回答平衡回波的系统比较和固定激励的几何比较。

## 固定激励的七行对照

按 `tap_tcm_hardware_codesign_flagship_20261213/ablate.py` 对几何做嵌套替换。平面位置、错高和倾角都按每一根条带从实际端点布局取值，包含四根驱动条带和八根寄生条带。坐标原点为矩形腔中心，倾角从 $+z$ 朝局部横向测量。折顶中央下移 0.899377374 mm，边缘高度保持不变。详见 [84 根条带的坐标、角度与剖分](data/E2_ablation_geometry.csv)。

| 布局 | 水平位置 | 高度 | 倾角 | 顶面 |
| --- | --- | --- | --- | --- |
| S1 | S1 | 0 | 0 | 平 |
| roof_only | S1 | 0 | 0 | 折 |
| xy_only | S2 | 0 | 0 | 平 |
| xy_height | S2 | S2 | 0 | 平 |
| xy_angle | S2 | 0 | S2 | 平 |
| flat_top | S2 | S2 | S2 | 平 |
| S2 | S2 | S2 | S2 | 折 |

两个独立的折顶对照为 S1 与 roof_only、flat_top 与 S2。xy_only、xy_height、xy_angle 和 flat_top 在共同水平位置下给出高度与倾角的 $2\times2$ 对照。改变几何会改变端口接收功率，各行都保留实际双回波偏差。消融行 S1 的命令来自 S2，不能把这一行当成表 I 中已配平的 S1。

七行同用原 8 格每侧腔壁、$14\times2$ 条带、中心横截面馈电和交替对角线。核验每个布局的边数为 $1\,152+12\times68=1\,968$，三角形数为 $768+12\times56=1\,440$。两个端点读取既有 RWG 档案。五个中间布局在四个频点分别求空腔与球的十二端口阻抗。$8^3$ 网格用于局部材料导数，$16^3$ 球仅用于回波核对。

按 `paper_b_absolute_spectrum_20261216/motion_ie.py` 的互易公式，每根条带在局部径向、横向、高度和倾角四个坐标上取导数，单位扰动为 0.30 mm、0.30 mm、0.30 mm 和 $1^\circ$，核的中心差分步长为归一化单位的 $10^{-4}$。若 $I$ 是全部端口电流解，$I_s$ 是该条带上的电流系数，$L_s$ 是对应金属互阻抗行块的导数，$F_s'$ 是条带至体素的场块导数，$p=(jk/\eta)\chi E$ 是离散极化源，则

$$
W=I_s^T\bigl(L_s I-(F_s')^T p\bigr),\qquad
\partial Z=W+W^T .
$$

空腔取 $p=0$。馈电随条带刚体运动，自阻抗块保持不变。这里用普通转置。48 个刚体导数与 72 个电路误差导数合并后，在四频共同消除 120 个参数。见 [场解与互易核验](data/E2_ablation_field_audit.csv) 和 [几何消融结果](data/E2_unified_ablation.csv)。

20 个新场文件逐一通过边数、站位、数组维数及有限性核对。驱动方程相对残差最大 $1.48\times10^{-13}$，三种背景阻抗的相对互易误差最大 $3.13\times10^{-14}$，空腔与球之间的互易材料恒等式相对误差最大 $4.69\times10^{-13}$。所有背景的 $(Z+Z^H)/2$ 最小特征值下界为 $0.44089\,\Omega$。导数中的转置对称性由构造保证，不能用来独立证明导数精度。各频场任务耗时 24.98–42.90 秒，合计 CPU 671.99 秒，记录的单进程峰值内存最大 607.31 MiB。

## 固定命令能否兼得等回波

**七行中只有 S2 在冻结命令下满足两种回波目标。** 以 3.50 GHz 为例，S1 的球体回波功率相对目标低 10.903 dB，xy_only 低 12.548 dB。这在物理上会影响信噪比，所以几何消融只说明装置在同一激励下的总体变化，不能将其全部解释为对称性变化。

对每频的每个码 $i$，将一阶回波功率和 $16^3$ 球扣空波功率分别除以原目标，构成二维点 $u_i$。冻结计划给出 $\sum_i w_i u_i/20$。以归一化误差的最大绝对分量不超过 $10^{-8}$ 作为等回波的数值判据。另作一次纯可行性检验，仍固定 20 个码，允许驻留在原下限与总预算约束下变化。令 $a=0.035/20$，则 $w_i/20=a+(1-20a)\lambda_i$，其中 $\lambda_i\geq 0,\ \sum_i\lambda_i=1$。因此可达域恰为

$$
\mathcal P=a\sum_i u_i+(1-20a)\operatorname{conv}\{u_1,\ldots,u_{20}\}.
$$

[逐频功率、目标和可行性](data/E2_ablation_echo.csv) 给出 $(1,1)$ 到 $\mathcal P$ 的欧氏距离及各边外法向有符号距离的最大值。3.50 GHz 的 S1 距离为 0.59810，该频只有 xy_angle 和 S2 的支持集允许双配平。S1、roof_only、xy_only、xy_height、xy_angle、flat_top 和 S2 可行的频点数依次为 3、3、1、2、4、3、4。此检验没有改变任何秩或成像实验的执行表。换用 S1 自身冻结码时，须按表 I 的结果判读。

可用 [560 个码的双功率和可达域顶点候选](data/E2_ablation_echo_states.csv) 直接验算。S1 在 3.50 GHz 的 20 个候选点中，球回波功率最多为目标的 40.201%。因为凸组合无法超过这个最大值，即便放弃一阶回波约束也无法用这组码达到球回波目标。

## 已有前瞻盲测的独立核对

复用 2026-12-16 归档的十个已曝光目标及其冻结预测评分，未增加样本或重新反演。

1. [排程表](data/E2_imaging_schedule.csv) 逐项核对八个装置、四频、每频 20 条命令的码字、路由和驻留。`word` 应按八字符文本读入并保留前导零。每频 20 个不同码，总驻留 20，最小驻留不低于 0.035。Virtual VNA 沿用 S1 数据。
2. 从每件目标和空腔的历史十二端口阻抗，按冻结负载、装配误差、驻留及原有噪声重新合成主动四口上三角的十个复数。几何装配误差已在归档场内。逐项比对 680 个观测 ID、2,720 个单频包、544,000 个复数，最大绝对误差 $4.97\times10^{-16}$。见 [逐包来源与误差](data/E2_imaging_packets.csv)。八个装置有标称数据，其中六个还有十次装配偏差数据。
3. 从历史 `data/results.csv` 的逐目标记录复算 50 行中位数、触发次数与双盲波通过数。先在同一目标内对装配取中位数，再在十件目标间取中位数。归档 `data/summary.csv` 的区间原样保留，历史计时也保留原口径。原评估器在共同 S1 装置上取 3.00 GHz 隐藏八口 H、3.60 GHz 全十二口 O 的扣空波，两个相对误差都不超过 0.10 才计通过。`switched` 在零初值的白化残差 RMS 超过 1.25 时使用软约束结果，费用含两段计算。见 [50 行评分核对](data/E2_imaging_replay.csv)。

| 装配 | 布局 | 方案 | 材料相对误差 | IoU | H、O 同时通过 |
| --- | --- | --- | ---: | ---: | ---: |
| 标称 | S1 | 零初值 | 0.68354 | 0.56727 | 10/10 |
| 标称 | S2 | 零初值 | 0.56301 | 0.64744 | 10/10 |
| 标称 | G3 | 零初值 | 1.34607 | 0.00000 | 0/10 |
| 偏差 | S1 | 零初值 | 0.95640 | 0.35644 | 90/100 |
| 偏差 | S2 | 零初值 | 1.69175 | 0.14922 | 48/100 |
| 偏差 | S1 | 切换 | 0.70841 | 0.46452 | 99/100 |
| 偏差 | S2 | 切换 | 0.66011 | 0.56095 | 96/100 |
| 偏差 | G2 | 切换 | 0.62875 | 0.59516 | 100/100 |

偏差组分母 100 代表十件材料各十次装配。S2 的标称优势在装配偏差下对算法敏感。切换后 S2 的材料中位误差低于 S1，但双盲波通过数少三次，且 G2 在这一组的两项指标均优于 S2。局部秩证书不能保证非线性恢复成功。

## 复现

原始档案均来自 Inv_SLAM 的 Huijie Zheng 与项目组。端点使用 `.artifacts/paper_b_absolute_spectrum_20261216/em/RWG_{layout}_{MHz}.npz` 及同一归档的 `fem/dg/{layout}_RWG_{MHz}_{background}.npz`。中间布局调用该研究 `integral.py` 的 Galerkin 核，并沿用 `motion_ie.py` 的刚体导数。坐标与原始执行表取 `research/paper_b_observability_p0p1_validation_20261216/locked/designs.json`，目标功率取同一研究下 `src/tap_tcm_hardware_codesign_flagship_20261213/data/frozen_layout.json`。成像读同一研究的 `data/schedules.csv`、`data/observations.csv`、`data/results.csv` 和 `data/summary.csv`。

在项目根目录运行。`fields` 适合远端计算，需要 NumPy、SciPy、C++17 编译器和相邻归档的源文件。编译及缓存留在本轮 `AUDIT_OUT`。`checks` 对读取的 20 个中间布局场文件审计后生成表格。`imaging` 仅读取 P0/P1 的 `locked`、`data`、原始 `legal`、`waves` 和 `truth/inputs.npz`，仅使用最后一个文件的噪声和电路装配数组。

```sh
base=research/paper_b_tap_final_audit_20261217
export AUDIT_OUT=.artifacts/paper_b_tap_final_audit_20261217
export PB_IMAGING_DATA=.artifacts/paper_b_observability_p0p1_validation_20261216
python -B "$base/ablation.py" geometry
python -Bu "$base/ablation.py" fields --workers 2
python -B "$base/ablation.py" checks
python -B "$base/ablation.py" echoes
python -B "$base/ablation.py" imaging
```
