# 复算独立场解

见[场方法与结果](EM_ZH.md)和[事先设计及后续计算](EM_PLAN_ZH.md)。几何只读上级的 `locked/designs.json` 中 S1、S2 的 `geometry`。两种球均用原论文给定的固定数值积分，不读取任何额外材料或噪声。生成计算与对照分开。所有场计算均用双精度，长度单位是 3 GHz 自由空间波长。测试机器为 24 GB Apple M4，Python 3.13.13，依赖版本见 [requirements.txt](requirements.txt)。若从归档四面体起步，不需要 Gmsh。

## 入口

在项目根目录执行。下载后的 `PB_EM_STORE` 应指向直接包含 `mesh/` 和矩阵文件的目录。`PB_EM_OUTPUT` 可指向任意可写的复算表目录，省略时输出到源文件目录。外部复算可用独立 Python 环境安装上述依赖，不需要父程序模块。归档 `npz` 均用 `allow_pickle=False` 打开。

```sh
em=research/paper_b_observability_p0p1_validation_20261216/em
export PB_EM_PYTHON=Gaussian/.venv_nn/bin/python
export PB_EM_STORE="$PWD/.artifacts/paper_b_observability_p0p1_validation_20261216/em"
export PB_EM_OUTPUT="$PB_EM_STORE/checked"
sh "$em/reproduce_em.sh" summary
sh "$em/reproduce_em.sh" one S1 L2p 3000 sphere
```

- `summary` 仅检查归档的矩阵、几何、材料、无源性、互易性和 S1 奇偶性，生成文件清单和汇总成本。不需要场向量和稀疏分解。
- `one` 从归档四面体重新全分解求一个频率和背景，比较 `z`、`dz`、`dg`。顺序为几何、场层、MHz、背景。背景可选 `empty`、`sphere`、`sphere16`，末项只对照 `z`。在增强层采用独立完整稀疏分解，可对照批量程序的分块复算。参见 [direct_replay.csv](direct_replay.csv)。
- `check` 还需全套 `fields/`。它从边系数重放功率、场方程、片电流关系、材料及机械微分，并单独完成四个完整分解对照。
- `from_mesh` 从八组标称网格出发，重新生成全部波阻抗、导数和复场，再执行 `check` 与 `summary`。若已下载完整矩阵，请复制 `mesh/` 至独立场目录后运行，以保留原始记录。
- `generate` 连同四面体一起重新生成。Gmsh 版本、几何内核及浮点差异可能改变单元划分。默认逐例单线程求解，峰值内存随并发进程数增加。下面示例使用另一个存储位置。

```sh
export PB_EM_STORE="$PB_EM_STORE/rebuilt"
export PB_EM_OUTPUT="$PB_EM_STORE/tables"
sh "$em/reproduce_em.sh" generate
```

### 单独核对网格

下例在另一个目录重新生成八套四面体并逐数组比较，排除计时等元数据。先让 `PB_EM_STORE` 指向收到的原网格和矩阵所在目录。若使用随运行目录安装的 Gmsh，可将其库目录加入 `PYTHONPATH`。

```sh
repeat="$PB_EM_STORE/repeat_mesh"
PB_EM_STORE="$repeat" "$PB_EM_PYTHON" -B "$em/em_mesh.py" --level L1 L2 L3 L2r
"$PB_EM_PYTHON" -B "$em/em_replay.py" --compare-grids "$repeat/mesh" --out "$PB_EM_OUTPUT"
```

[同机网格重放记录](mesh_replay.csv) 中每套有 14 组待比数组。另一个系统若得到不同的四面体，可直接复用存档网格来隔离网格器差别。

## 文件说明

[清单](PACK_FILES.csv) 给出相对 `PB_EM_STORE` 的路径、用途、字节数。`mesh` 加 `ports` 共 152 个文件，63,835,844 字节，构成小型复算包。`field` 的 144 个文件合计 1,665,242,597 字节，为可由网格重新求解的完整场，若发布包未含这些大数组，用 `from_mesh` 重算。`L2p` 复用 `L2` 网格，`L4` 复用 `L3`，`L2r` 使用独立近域加密网格。

|文件|内容|
|---|---|
|`mesh/S1_L2.npz` 等|`xyz` 三维节点，`tet` 四面体，`wall` 外壁三角形，`foil` 各电阻片细三角形，`mirror` 镜面。`cell` 标记末尾 ROI 四面体所属的八阶体素。`ctr,v,w,move` 为实际条带中心、长轴、宽轴和以参考波长归一的平移向量。|
|`S1_L2p_3000_sphere.npz` 等|`z` 为 12×12 开路阻抗，`dz` 为 512×12×12 逐格材料导数，`dg` 为 48×12×12 机械导数。`x` 为 512 个实对比度。`meta` 是 JSON 字符串，含装配、求解与检验信息。`sphere16` 只输出 `z` 和 4096 格 `x` 及元数据。|
|`fields/` 下同名文件|`E` 为每端 1 A 开路激励下的场系数，`j` 为条带面电流通量。每列对应一个端口。S1 只存上半场。`E` 是正文采用的反号场，增强层的附加系数排在普通边之后。|
|[matrix_metrics.csv](matrix_metrics.csv)|各工况原场方程残差、功率、端口读出误差、网格自由度、峰值和成本。`build_s` 同一场层四频共享，若单列成每条记录请勿逐行重复相加。|
|[mesh.csv](mesh.csv)、[ports.csv](ports.csv)|空气首层、单元质量、网格计时、阻抗各部分对角贡献。长度为参考波长，阻抗单位 Ω。|
|[derivative_checks.csv](derivative_checks.csv)、[analytic_modes.csv](analytic_modes.csv)|3 GHz 微分核验及矩形腔光滑试验场的插值结果。|
|[volume_pairs.csv](volume_pairs.csv)|同一场空间中 8³、16³ 球给出的阻抗差。以 16³ 的全阻抗及扣空阻抗作两种分母。|
|[costs.csv](costs.csv)|每套场空间、布局的独立求解与共享准备成本。附加重放由单独表格记录。|

`em_fem.py` 的 `System` 与 `em_enrich.py` 的 `Enriched` 构造复算算子。`a.nodal` 是实际节点，`a.tet` 每行按节点号递增。六条局部边按 `np.triu_indices(4,1)` 排列，低号到高号。`a.ix` 的 −1 表示镜面删除的切向边，使用零系数。`a.ig` 是增强层梯度索引。`a.T` 和 `a.R` 分别为场与通量的交叉质量、含片电阻的通量质量。`a.B.T @ j` 应等于 12 阶单位阵。`dz` 的空间顺序为 x、y、z，z 变化最快。`dg[4*r:4*r+4]` 依次对应第 r 条带的归一法向、切向、高度、角度。机械单位与主文一致，平移为 0.30 mm，角度为 1°。隐藏条带的切向导数按距面中心的距离参数，负侧方向随之反向。每一背景的 `dg` 是该背景的原始阻抗导数，下游按各自实际负载电流组成波导数后再扣空。
