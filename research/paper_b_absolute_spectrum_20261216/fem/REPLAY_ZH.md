# 复算独立边元、局部反应与装配导数

[方法](FEM_ZH.md) · [数值核验](CHECKS_ZH.md) · [本轮文件清单](ARCHIVE.csv) · [上轮只读依赖](PRIOR_FILES.csv) · [观测编号](OBSERVATIONS.csv)

全部工况取自已公开的 S1、S2 与同一个标定球。原始实验属于 Paper B 已曝光的数值参考族。新的 408 个端口记录以 `pb_absolute_20261216` 登记，空场为 `pb_reference_empty`，球为 `pb_reference_sphere`。完整编号例如 `pb_reference_sphere/S2/A7/3500/sphere16/ports`。机械微分、外缘局部求解、数值差商和相同球的不同积分不能单列为新物体。

## 最短路径

从项目根运行，保留 `research/` 和 `.artifacts/` 的相对位置。版本见 [requirements.txt](requirements.txt)。同机用 Python 3.13.13、C++17 编译器和单线程数值库。已有网格时无须调用 Gmsh。复算图表使用 Matplotlib。复算单个端口矩阵只需要上轮对应源文件与网格、本轮的 `local/` 反应块、当前端口文件。A5、A6、A7 等层还需同号 D 网格。重算已有反应块的端口读出不需要先编译 C++。

```sh
fem=research/paper_b_absolute_spectrum_20261216/fem
export PYTHON=Gaussian/.venv_nn/bin/python
sh "$fem/reproduce_fem.sh" summary
sh "$fem/reproduce_fem.sh" one S1 D2 3000 sphere
sh "$fem/reproduce_fem.sh" one S1 A2 3000 sphere
```

外部环境可将 `PYTHON` 换成已安装依赖的解释器绝对路径。`one` 的参数依次为布局、层、MHz、`empty` 或 `sphere` 或 `sphere16`。它用新的消元排序完整求解所有 12 端口，再与阻抗存档比较。空场和 8³ 球额外解一组指定介质方向的线性化场方程。`summary` 对已具备两布局四频三背景的层汇总，检查上轮依赖、几何、无源性、互易性、能量、材料数组、导数尺寸和奇偶性。拿到全量端口包时应为 408 行。若只具备部分层，请查看命令实际行数。

本轮已实际执行两个单例、汇总和完整的 `check` 串联入口。全部 408 个场重新代回离散方程，20 张表共 4,739 行。排除重新计时与进程内存列后，与分阶段版本逐项相同。全套生成、局部反应、独立求解与差商按阶段运行。以下串联入口便于按相同条件重建，未再从零重复整套耗时的计算。

## 可选的完整重建

```sh
sh "$fem/reproduce_fem.sh" check
sh "$fem/reproduce_fem.sh" fresh
```

- `check` 读取完整场向量，做原场方程核验、两个固定端点的静电与动态全分解、连续奇异积分、馈宽与外壁互易恒等式核验。已有完整场时使用。若没有 `fields/`，可通过 `from_mesh` 或 `fresh` 重建。
- `fresh` 默认使用独立的 `.artifacts/paper_b_absolute_spectrum_20261216/fem_rebuilt/`。保留原 L2、L2r、L3 网格，重新生成 D4 至 D7 空气网格。随后求 D、F、W、A 和指定层机械微分。面网格、球和传感器位置不依赖原场矩阵。C2 等静电端口只在最后核对时读取。
- `from_mesh` 执行同一流程但直接读取本轮八个新增网格。可把已有 `mesh/` 复制到新目录，用 `FEM_OUT` 指定该目录后运行。计算已完成的主场会按文件和日志跳过。需要完全独立的重算时应使用新的工作目录。
- `PB_BASE_DATA` 可指定上轮 `.artifacts/paper_b_observability_p0p1_validation_20261216`。`PB_EM_STORE` 可直接指定其中的 `em/`。`FEM_SOURCE` 是上轮场源目录。`PB_ABSOLUTE` 是本轮工作根。`FEM_OUT` 直接覆盖本轮 `fem/` 路径，优先级最高。`FEM_TABLES` 指向复算明细，默认在工作目录下的 `checked/`。`FEM_BUILD` 可指定小型动态库的编译目录。上轮依赖共 85 个文件、33,284,413 字节，包含六个 Python 源、几何、六个网格与 72 个静电端口。
- 只重建一档时可以依次运行 [outer.py](outer.py)、[reaction.py](reaction.py)、[full.py](full.py)、[mechanical.py](mechanical.py)。D2、D2r、D3 复用上轮网格，不运行 `outer.py`。例如 D7 使用 `--grids 7 --layouts S2 S1`，全场脚本另加 `--modes D`。同网格交替对角线用 `alternate.py --grids 7 --layouts S2 S1 --stages local full dg`。独立核对正负几何位移时才加 `fd`。这些命令均通过上述 Python 解释器运行。
- 图用 `"$PYTHON" "$fem/figure.py"` 从本目录两个固定数值表重绘 [SVG](reaction.svg) 和 [PDF](reaction.pdf)。

## 数组和证据

[归档索引](ARCHIVE.csv) 的 `file` 相对本轮 `fem/` 数据目录。这里列的是场验证文件，外部积分方程、谱和配平另由上级报告给出。408 个 `fields` 文件合计 5,100,489,789 字节，可由网格生成。其他 772 个文件合计 329,939,063 字节。

|相对位置|内容及读取方式|
|---|---|
|`S2_D2_3500_sphere.npz` 等|`z` 为 12×12 开路阻抗，`current` 为每口 1 A 的片通量。`dz` 为 512×12×12 体素导数，z 轴变化最快。`x` 为对应球的实对比度或空场。16³ 只有阻抗、材料、通量和能量等量，无 8³ 导数。|
|同一文件的 `loss_strip`、`loss_wall`、`patch`、`magnetic`、`electric`|已经包含全域倍数。前两项加上虚数单位乘以后三项的“片修正加磁项减电项”应得到 `z`。`meta` 为 JSON 字符串。|
|`fields/` 下同名文件|`E` 为反号电场的有向边系数。S1 只存上半域。W 的理想壁切向边填零。|
|`local/S2_D2.npz` 等|`continuous` 为四频连续片电抗，`discrete` 为同频同片局部离散电抗，`dynamic` 为前者减后者，`static` 是同积分精度的纯静电极限修正。后三者按频率、片号、行、列排列。频率顺序为 2700、3000、3150、3500 MHz。`central` 和 `wide` 是窄馈与宽馈通量向量。|
|`dg/` 下同名文件|`dg` 为 48×12×12，分项 `bulk`、`own`、`neighbor` 依次为原场几何、该片局部修正与邻片对局部修正的变化。按每带法向、侧向、高度、倾角排列，每单位是 0.30 mm 或 1°。`offset` 文件保存独立差商两端。|
|`identities/`|`reaction` 文件保存静电状态电流和连续向量势、延迟电荷、局部离散项及积分阶次重组。其余 72 个文件为读出权重两项及理想壁反作用。|
|`log/`|每次共用分解的一组时间与稀疏规模。`timings.csv` 汇总时只收一次实际共享准备费用。按每份端口文件重复累加准备时间会高估费用。|

全部 NPZ 数组用 `numpy.load(path,allow_pickle=False)` 读取。每个场工况的组织与校验见 [audit.py](audit.py)。同机用 [verification.py](verification.py) 与 [identity.py](identity.py) 分别核对局部求积和三种端口恒等式。
