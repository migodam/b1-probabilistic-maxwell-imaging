# C4 三维场的重放与封装

先看 [EM_ZH.md](EM_ZH.md) 和 [冻结合同](FREEZE_ZH.md)。图表和代码都只用本目录，不引入母稿求解库。运行于 macOS Apple M4、24 GB，Python 3.13.13，NumPy 2.5.3，SciPy 1.18.1，Matplotlib 3.11.1。普通 Linux 也可运行。所有数组为 NumPy 的 `npz`，读取时禁用 pickle。脚本内将 BLAS 和 OpenMP 设为单线程。主试验使用单线程 SuperLU，垂向加密的三个频点各占一个进程。默认一键再生成采用串行，避免对内存提出额外要求。

## 三种复现方式

在项目根目录执行下列命令。只有 `one` 或 `regenerate` 时可以不下载原始数组。`replay` 需要按清单解压数据。

```sh
src=research/paper_c_interventions_20261215/em3d
export C4_PYTHON=Gaussian/.venv_nn/bin/python
export C4_EM_STORE="$PWD/.artifacts/paper_c_interventions_20261215/em3d"
export C4_EM_REPORT="$C4_EM_STORE/recomputed"
sh "$src/reproduce_em.sh" one fine 4 slot series
sh "$src/reproduce_em.sh" replay
```

下载包时将 `src` 设为含本文件的目录，`C4_EM_STORE` 指向直接含 `fields/`、`auxiliary/` 等子目录的解压目录。普通 Python 环境可移除 `C4_PYTHON` 变量，入口默认使用 `python3`。将 `C4_EM_REPORT` 设为可写的新目录，可保留原始报告各表。如果数据所在目录只读，请额外将 `MPLCONFIGDIR` 指向可写目录。首次安装依赖可用 `python3 -m pip install numpy scipy matplotlib`。

- `one` 按次序传入网格、GHz、几何、状态，完全重建一次场方程并求两个入射。如果已有该条数据，将检验电场与散射矩阵相对差。还可运行 `one vertical 4 slot isolation` 或 `one fine 2.5 bare bare`。本轮的[单态重放记录](replay_example.txt)供比对。网格与状态组合见 [field_index.csv](field_index.csv)。
- `replay` 从现成的全部复场重新构造边与面算子，做电磁残差、功率与裸 DUT 核对，再读已封存的预测和真值评分。最后从合法输入独立重跑每一预测并给出差值，重算固定导纳下界，生成主表、清单和两幅矢量图。原数组无须修改。`endpoint_replay.csv` 的 `rerun_max_rel_pct` 记录同一实现重跑与归档输出的最大相对差，跨机器分解顺序、收敛判据附近的细小差别尤其可能影响失配工况。
- `regenerate` 重新求解全部 351 个三维场系统，再拟合、重新评分与作图。以下示例在独立目录输出。`acquire_em.py --resume` 单独提供场求解续跑，恢复的批耗时只计剩余工作，`resumed=1` 时请勿作为从零的预算。

```sh
export C4_EM_STORE="$PWD/.artifacts/paper_c_interventions_20261215/em3d/rebuild"
export C4_EM_REPORT="$C4_EM_STORE/recomputed"
sh "$src/reproduce_em.sh" regenerate
```

## 数据结构与边界

[PACK_FILES.csv](PACK_FILES.csv) 列出整包相对于 `C4_EM_STORE` 的 522 个必需文件。归档或恢复时保留子目录和文件名。若仅携带源码，也可从 `regenerate` 再造自己的版本。源码在本目录中，顺序为 `common_em.py`、`yee.py`、`contacts.py`、`acquire_em.py`、`estimate_em.py`、`check_fields.py`、`score_em.py`、`summarize_em.py`、`figures_em.py` 和 `reproduce_em.sh`。

|相对位置|件数|内容和用途|
|---|---:|---|
|`fields/*.npz`|324|每个场的 `E` 是边电压复矩阵，按 x、y、z 三组活动边依次存储。各组由 `Yee.edges[轴]` 的布尔掩码按 C 序展开。两列代表两组 1 W 独立入射。`S` 是两输入端散射。`metrics` 是求解器记录，几何用 `dims` 和 `spacing_mm` 表示。|
|`c4_*_log*.csv`|18|场索引和批时间，每套网格每个频点各两张。|
|`auxiliary/`|36|27 组附加场、归一导纳和散射，以及九张原始索引。电压约束解的两列以 1 V 为激励，其余为 1 W。|
|`legal/*.npz`|36|唯一传给 `estimate_em.py` 的数据。含 `clean`、`noisy` 两组 6×2×2 波矩阵，`loads` 是 5×2×2 增量，`za`、`zb` 为两种归一串联阻抗，`extra_p`、`extra_q` 为两组已知外测设计。|
|`predictions/`|72|每一观测配置一个数组包和一张表。字段按 `clean_multi_` 等前缀区分视图与方法，`U`、`S`、`hold_p`、`hold_q` 是四个主要输出，另含四组根、拟合轨迹和数值诊断。|
|`truth/*.npz`|36|离线裸 DUT、独立上游及两组真实外测波。四个几何保存相同的独立裸 DUT 和上游分离解，统计仍是一个设计。|

[OBSERVATIONS.csv](OBSERVATIONS.csv) 的 ID 如 `c4_vertical_f4_slot__clean` 与 `c4_vertical_f4_slot__noisy`，同一 `legal/c4_vertical_f4_slot.npz` 内按后缀选择波。每个 2×2 矩阵的行是接收通道，列是入射通道，波参考阻抗为 50 Ω。导纳用 50 Ω 相乘归一，阻抗用 50 Ω 相除归一。场计算用 SI 制，读出场电势为 V，电场须除边长（m）。`fields/` 与 `auxiliary/` 都含可揭示真实终端响应的信息，仅供离线复查。三个估计方法严格共用原始观测，含噪声的视图在每个频率按同一方向扰动三个网格和四个几何的六个校准状态。
